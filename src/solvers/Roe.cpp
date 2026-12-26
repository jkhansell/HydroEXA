#include <solvers/Roe.H>
#include <solvers/kernels/Roe.H>
#include <boundaries/BCFill.H>
#include <utils/Logging.H>

#include <memory>

amrex::Real
Roe::compute_dt_Impl(const amrex::Vector<amrex::MultiFab>& U,
                     const amrex::Vector<amrex::MultiFab>& terrain,
                     const amrex::Vector<amrex::Geometry>& geom,
                     int lev, amrex::Real cfl) {
    BL_PROFILE("Roe::compute_dt_Impl");
    
    // 1. Use the incoming function parameters instead of hidden mesh_state dependencies
    const auto dx = geom[lev].CellSizeArray();
    const amrex::MultiFab& S = U[lev];
    const amrex::MultiFab& Terrain = terrain[lev];

    amrex::ReduceOps<amrex::ReduceOpMin, amrex::ReduceOpMax> reduce_op;
    amrex::ReduceData<amrex::Real, amrex::Real> reduce_data(reduce_op);

    using ReduceTuple = decltype(reduce_data)::Type;

#ifdef AMREX_USE_OMP
#pragma omp parallel if(amrex::Gpu::notInLaunchRegion())
#endif
    {
        for (amrex::MFIter mfi(S, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            // Rename to avoid shadowing the argument parameter vector 'U'
            const auto& arr = S.const_array(mfi);
            const auto& z_arr   = Terrain.array(mfi);
            
            const amrex::Real dxx = dx[0];
            const amrex::Real dyy = dx[1];
            
            reduce_op.eval(bx, reduce_data, 
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
                {
                    
                    if (std::abs(z_arr(i,j,k,0) - (-9999.0)) < Tolerances::TOL10()) {
                        return {1.e30, 0.0};
                    }

                    amrex::Real h = arr(i,j,k,0);
                    amrex::Real dt_cell = 1.e6; 
                    amrex::Real maxu = 0.0;
                    
                    if (h > 1.e-12) {
                        amrex::Real u = arr(i,j,k,1) / h;
                        amrex::Real v = arr(i,j,k,2) / h;
                        // Fixed: Correct namespace resolution for GRAV
                        amrex::Real c = std::sqrt(PhysConstants::GRAV() * h);

                        // Split 1D CFL (matching serghei): dt = min(dx/(|u|+c),
                        // dy/(|v|+c)).  This is 2× less restrictive than the
                        // unsplit 2D form on square cells, giving ~2× fewer
                        // steps with no measurable accuracy loss on the
                        // benchmark cases (plateau wiggle is CFL-insensitive).
                        dt_cell = std::min(dxx / (std::abs(u) + c),
                                           dyy / (std::abs(v) + c));
                        maxu = std::max(std::abs(u), std::abs(v));
                    }
                    return {dt_cell, maxu};
                }
            );
        }
    }

    // Extract the LOCAL minimum from the GPU to the CPU
    ReduceTuple local = reduce_data.value();
    amrex::Real dt_est = amrex::get<0>(local);
    amrex::Real max_vel = amrex::get<1>(local);

    LOG_STREAM(EXPL) << "[compute_dt] lev=" << lev << " dt=" << dt_est
                     << " max|vel|=" << max_vel;

    // dt collapse = single-cell velocity explosion. Stop instead of spinning
    // at dt=0; the per-step max|vel| trace above shows the growth history.
    if (dt_est < 1.e-12) {
        LOG_ERROR("compute_dt: dt collapsed on lev " + std::to_string(lev)
                  + " (dt=" + std::to_string(dt_est)
                  + ", max|vel|=" + std::to_string(max_vel) + ")");
    }

    // Apply CFL multiplier to the global safe estimate
    dt_est *= cfl;

    return dt_est;
}

void Roe::tag_cells_Impl(amrex::TagBoxArray& tags,
                         const amrex::MultiFab& U,
                         const amrex::MultiFab& terrain,
                         const amrex::Geometry& geom,
                         int lev,
                         amrex::Real time,
                         const PhysicsParameters& phys_params)
{
    BL_PROFILE("Roe::tag_cells_Impl");

    const auto dx = geom.CellSizeArray();
    const amrex::Real z_thresh = phys_params.z_grad_thresh[lev];
    const amrex::Real h_thresh = phys_params.h_grad_thresh[lev];
    const amrex::Real u_thresh = phys_params.umag_grad_thresh[lev];

    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto tag_arr = tags.array(mfi);
        const auto u_arr   = U.array(mfi);
        const auto z_arr   = terrain.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            // Check NODATA bounds (-9999.0)
            if (z_arr(i+1,j,k,0) == -9999.0 || z_arr(i-1,j,k,0) == -9999.0 ||
                z_arr(i,j+1,k,0) == -9999.0 || z_arr(i,j-1,k,0) == -9999.0) {
                return;
            }

            bool tag_cell = false;

            // Component 0: h, Component 1: hu, Component 2: hv
            amrex::Real h_c = u_arr(i,j,k,0);
            
            // Depth gradients
            amrex::Real dhdx = (u_arr(i+1,j,k,0) - u_arr(i-1,j,k,0)) / (2.0 * dx[0]);
            amrex::Real dhdy = (u_arr(i,j+1,k,0) - u_arr(i,j-1,k,0)) / (2.0 * dx[1]);
            if (std::sqrt(dhdx*dhdx + dhdy*dhdy) > h_thresh) {
                tag_cell = true;
            }

            if (time <= 1.0e-8){
                amrex::Real dzdx = (z_arr(i+1,j,k,0) - z_arr(i-1,j,k,0)) / (2.0 * dx[0]);
                amrex::Real dzdy = (z_arr(i,j+1,k,0) - z_arr(i,j-1,k,0)) / (2.0 * dx[1]);
                if (std::sqrt(dzdx*dzdx + dzdy*dzdy) > z_thresh) {
                    tag_cell = true;
                }
            }
            

            // Velocity magnitude gradients (using small epsilon for dry bed safety)
            if (!tag_cell) {
                constexpr amrex::Real eps = 1.0e-6;
                
                auto get_u_mag = [=](int ii, int jj, int kk) {
                    amrex::Real h  = u_arr(ii,jj,kk,0);
                    amrex::Real hu = u_arr(ii,jj,kk,1);
                    amrex::Real hv = u_arr(ii,jj,kk,2);
                    if (h < eps) return amrex::Real(0.0);
                    amrex::Real u = hu / h;
                    amrex::Real v = hv / h;
                    return std::sqrt(u*u + v*v);
                };

                amrex::Real u_mag_E = get_u_mag(i+1, j, k);
                amrex::Real u_mag_W = get_u_mag(i-1, j, k);
                amrex::Real u_mag_N = get_u_mag(i, j+1, k);
                amrex::Real u_mag_S = get_u_mag(i, j-1, k);

                amrex::Real dudx = (u_mag_E - u_mag_W) / (2.0 * dx[0]);
                amrex::Real dudy = (u_mag_N - u_mag_S) / (2.0 * dx[1]);

                if (std::sqrt(dudx*dudx + dudy*dudy) > u_thresh) {
                    tag_cell = true;
                }
            }

            if (tag_cell) {
                tag_arr(i, j, k) = amrex::TagBox::SET;
            }
        });
    }
}

void
Roe::compute_amrex_effective_fluxes(
    const amrex::Box& face_box,
    amrex::Array4<amrex::Real> const& U,
    amrex::Array4<amrex::Real const> const& Eta,
    amrex::Array4<amrex::Real const> const& terrain,
    amrex::Array4<amrex::Real> const& F,
    amrex::Array4<amrex::Real> const& S_minus,
    amrex::Array4<amrex::Real> const& S_plus,
    const amrex::Real dt, const amrex::Real dx, const int dir)
{
    const amrex::Real nx = (dir == 0) ? 1.0 : 0.0;
    const amrex::Real ny = (dir == 1) ? 1.0 : 0.0;

    const int offset_x = (dir == 0) ? 1 : 0;
    const int offset_y = (dir == 1) ? 1 : 0;

    amrex::ParallelFor(face_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        int li = i - offset_x;  int ri = i;
        int lj = j - offset_y;  int rj = j;

        // Reconstruct water depth h = max(0, Eta - terrain) inline.
        amrex::Real zi  = terrain(li, lj, k, 0);
        amrex::Real ni  = terrain(li, lj, k, 1);
        amrex::Real hi  = std::max(amrex::Real(0.0), Eta(li, lj, k, 0) - zi);
        amrex::Real hui = U(li, lj, k, 1);
        amrex::Real hvi = U(li, lj, k, 2);

        amrex::Real zj  = terrain(ri, rj, k, 0);
        amrex::Real nj  = terrain(ri, rj, k, 1);
        amrex::Real hj  = std::max(amrex::Real(0.0), Eta(ri, rj, k, 0) - zj);
        amrex::Real huj = U(ri, rj, k, 1);
        amrex::Real hvj = U(ri, rj, k, 2);

        // NODATA face: a bed at the -9999 sentinel means one side of this
        // face is outside the valid terrain database, so the face carries no
        // flux or source.  Without this test h = max(0, eta - (-9999)) would
        // fabricate a state ~eta + 9999 deep out of the sentinel.
        if (std::abs(zi + 9999.0) < Tolerances::TOL10() ||
            std::abs(zj + 9999.0) < Tolerances::TOL10())
        {
            for (int c = 0; c < 3; ++c) {
                F(i, j, k, c) = 0.0;
                S_minus(i, j, k, c) = 0.0;
                S_plus(i, j, k, c) = 0.0;
            }
            return;
        }

        amrex::Real fluxes[3] = {};
        amrex::Real S_m[3] = {};
        amrex::Real S_p[3] = {};
        roeSolver(hi, hui, hvi, zi, ni,
                  hj, huj, hvj, zj, nj,
                  fluxes, S_m, S_p, dt, dx, nx, ny);

        for (int c = 0; c < 3; ++c) {
            F(i, j, k, c) = fluxes[c];
            S_minus(i, j, k, c) = S_m[c];
            S_plus(i, j, k, c) = S_p[c];
        }
    });
}

void
Roe::compute_fluxes_Impl(SolverContext ctx, int lev, amrex::Real dt, amrex::Real time) {

    BL_PROFILE("Roe::compute_fluxes_Impl");

    std::swap(ctx.U_new[lev], ctx.U_old[lev]);

    amrex::MultiFab& U_n = ctx.U_new[lev];
    amrex::MultiFab& U_o = ctx.U_old[lev];
    amrex::MultiFab& Eta = ctx.Eta[lev];
    amrex::MultiFab& Terrain = ctx.Terrain[lev];

    AMREX_ASSERT_WITH_MESSAGE(U_n.nComp() >= 3,
        "Roe solver requires at least 3 state components (H, HU, HV) but U_n.nComp() = "
        + std::to_string(U_n.nComp()));

    const auto& amr_geom = ctx.geom[lev];
    const amrex::Real dx = amr_geom.CellSize(0);
    const amrex::Real dy = amr_geom.CellSize(1);

    // ------------------------------------------------------------------------
    // 1. FLUX REGISTER POINTERS
    // ------------------------------------------------------------------------
    amrex::FluxRegister* fr_as_crse = nullptr;
    if (ctx.do_reflux && lev < ctx.finest_level) {
        fr_as_crse = ctx.FluxRegisters[lev+1].get();
    }

    amrex::FluxRegister* fr_as_fine = nullptr;
    if (ctx.do_reflux && lev > 0) {
        fr_as_fine = ctx.FluxRegisters[lev].get();
    }

    if (fr_as_crse) {
        fr_as_crse->setVal(0.0);
    }


    // ------------------------------------------------------------------------
    // 2. ALLOCATE DUAL EFFECTIVE FLUXES (FL and FR)
    // ------------------------------------------------------------------------
    amrex::MultiFab F[AMREX_SPACEDIM];
    amrex::MultiFab S_minus[AMREX_SPACEDIM];
    amrex::MultiFab S_plus[AMREX_SPACEDIM];

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        amrex::BoxArray ba = ctx.grids[lev];
        ba.surroundingNodes(dir);

        F[dir].define(ba, ctx.dmap[lev], U_n.nComp(), 0);
        S_minus[dir].define(ba, ctx.dmap[lev], U_n.nComp(), 0);
        S_plus[dir].define(ba, ctx.dmap[lev], U_n.nComp(), 0);
    }

    // ------------------------------------------------------------------------
    // 3. COMPUTE DIRECTIONAL DUAL EFFECTIVE FLUXES
    // ------------------------------------------------------------------------
    const amrex::Real dx_local = dx;
    const amrex::Real dy_local = dy;
    const amrex::Real dt_local = dt;

    // fill coarse/fine boundaries
    // Rule R1: momenta cross as momenta; h is rebuilt below from the
    // transported free surface (Eta) over the grown region.
    {
        BL_PROFILE("Roe::fluxes::FillPatch");
        ctx.FillPatch(lev, time, U_o, ctx.UBCs, 1, U_o.nComp() - 1);
        ctx.FillPatchTerrain(lev, time, Terrain, ctx.TerrainBCs, 0, Terrain.nComp());
        ctx.FillPatchEta(lev, time, Eta, ctx.EtaBCs, 0, Eta.nComp());
    }

#ifdef AMREX_USE_OMP    
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {
        BL_PROFILE("Roe::fluxes::Kernels");
        for (amrex::MFIter mfi(U_o, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            auto const& statein = U_o.array(mfi);
            auto const& eta_arr = Eta.array(mfi);
            auto const& z_arr   = Terrain.array(mfi);

            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {

                amrex::Box face_box = mfi.nodaltilebox(dir);

                amrex::Real ds = (dir == 0) ? dx_local : dy_local;
                compute_amrex_effective_fluxes(
                    face_box, statein, eta_arr, z_arr,
                    F[dir].array(mfi), S_minus[dir].array(mfi), S_plus[dir].array(mfi),
                    dt_local, ds, dir
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3b. DUAL EFFECTIVE FLUXES FOR REFLUX
    //
    // The local update above is equivalent to
    //     U_i^{n+1} = U_i^n - dt/dx (D_plus(i+1) - D_minus(i)) - ...
    // with
    //     D_plus  = F + S_plus   (face flux seen by the cell on the LEFT)
    //     D_minus = F - S_minus  (face flux seen by the cell on the RIGHT).
    //
    // Flux registers must therefore receive the side-selected D, not the bare
    // physical F: the coarse-fine correction has to agree with the source
    // upwinding that actually entered each cell's update.
    // ------------------------------------------------------------------------
    amrex::MultiFab D_minus[AMREX_SPACEDIM];
    amrex::MultiFab D_plus[AMREX_SPACEDIM];

    if (ctx.do_reflux)
    {
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            D_minus[dir].define(F[dir].boxArray(), F[dir].DistributionMap(),
                                U_n.nComp(), 0);
            D_plus[dir].define(F[dir].boxArray(), F[dir].DistributionMap(),
                               U_n.nComp(), 0);

            // Fused kernel: compute both D_minus and D_plus in one pass.
            // D_minus = F - S_minus,  D_plus = F + S_plus
            for (amrex::MFIter mfi(D_minus[dir], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const amrex::Box& bx = mfi.validbox();
                auto Dm = D_minus[dir].array(mfi);
                auto Dp = D_plus[dir].array(mfi);
                auto F_a  = F[dir].array(mfi);
                auto Sm = S_minus[dir].array(mfi);
                auto Sp = S_plus[dir].array(mfi);
                amrex::ParallelFor(bx, U_n.nComp(),
                    [Dm, Dp, F_a, Sm, Sp] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
                    {
                        Dm(i,j,k,n) = F_a(i,j,k,n) - Sm(i,j,k,n);
                        Dp(i,j,k,n) = F_a(i,j,k,n) + Sp(i,j,k,n);
                    });
            }
        }
    }


    // ------------------------------------------------------------------------
    // 4. LOCAL CONSERVATIVE CELL UPDATE (Exact Fluctuation Differencing)
    // ------------------------------------------------------------------------
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {
        BL_PROFILE("Roe::fluxes::Update");
        for (amrex::MFIter mfi(U_o, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const int ncomp = U_o.nComp();
            const amrex::Box& bx = mfi.tilebox();

            auto const& Fx = F[0].array(mfi);
            auto const& Fy = F[1].array(mfi);

            auto const& Sminus_x = S_minus[0].array(mfi);
            auto const& Splus_x  = S_plus[0].array(mfi);

            auto const& Sminus_y = S_minus[1].array(mfi);
            auto const& Splus_y  = S_plus[1].array(mfi);

            auto const& u_o = U_o.array(mfi);
            auto const& u_n = U_n.array(mfi);

            amrex::ParallelFor(bx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                for (int n = 0; n < ncomp; ++n)
                {
                    // Well-balanced augmented Roe: the source contribution that
                    // belongs to cell i is the lambda<0 part (S_plus) at its
                    // right face and the lambda>0 part (S_minus) at its left
                    // face. Applying it the other way round is downwind and
                    // breaks the C-property.
                    u_n(i,j,k,n) = u_o(i,j,k,n)
                                 - (dt_local/dx_local) * (Fx(i+1,j,k,n) - Fx(i,j,k,n))
                                 - (dt_local/dy_local) * (Fy(i,j+1,k,n) - Fy(i,j,k,n))
                                 - (dt_local/dx_local) * (Splus_x(i+1,j,k,n) + Sminus_x(i,j,k,n))
                                 - (dt_local/dy_local) * (Splus_y(i,j+1,k,n) + Sminus_y(i,j,k,n));
                }

                // --- Wet/dry clamp ---
                // The update can leave a cell that drained below zero depth,
                // or with momentum stranded on a film too thin to carry it.
                // Below TOLDRY the cell is dry: depth is clamped to zero and
                // both momentum components are discarded.  Between TOLDRY and
                // DEPTH the water is kept but the momentum is not: a thin film
                // has no meaningful transport, and letting it carry momentum
                // is how a drying front starts to chatter (serghei applies the
                // same rule at its hmin threshold).
                const amrex::Real h = u_n(i,j,k,0);
                if (h < Tolerances::TOLDRY())
                {
                    u_n(i,j,k,0) = std::max(h, amrex::Real(0.0));
                    u_n(i,j,k,1) = 0.0;
                    u_n(i,j,k,2) = 0.0;
                }
                else if (h < Tolerances::DEPTH())
                {
                    u_n(i,j,k,1) = 0.0;
                    u_n(i,j,k,2) = 0.0;
                }
            });
        }
    }

    
    // ------------------------------------------------------------------------
    // 5. PREPARE AND SYNCHRONIZE WITH FLUX REGISTERS
    //
    // Face-oriented selector.  The augmented Roe update is not a single-flux
    // finite-volume scheme: each cell sees its own effective face flux
    // (D_plus on its right face, D_minus on its left face).  At a coarse-fine
    // interface the reflux correction must use the effective flux belonging
    // to the side that owns the cell.  Correcting the coarse cell with the
    // bare physical F would mismatch the flux that actually entered its
    // update and break the C-property at the interface.
    // ------------------------------------------------------------------------
    if (ctx.do_reflux && (fr_as_fine || fr_as_crse)) {
        BL_PROFILE("Roe::fluxes::FluxRegisters");
        // No pre-zeroing pass: the selection kernel below sweeps every face of
        // the level and writes an explicit zero where the face is not a
        // coarse-fine interface, so a single pass fully defines both buffers.

        // 0 = coarse cell, 1 = covered by the next finer level.
        std::unique_ptr<amrex::iMultiFab> coarse_mask;
        if (fr_as_crse)
        {
            coarse_mask = std::make_unique<amrex::iMultiFab>(
                ctx.makeFineMask(U_n, ctx.grids[lev+1], ctx.RefRatio(lev), 0, 1));
        }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(U_o, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const int ncomp = U_o.nComp();

                // Grid box, not tile box: the coarse-fine interface faces are
                // always on a fine grid boundary, which may lie inside a tile
                // when tiling is enabled.
                const amrex::Box& grid_bx = ctx.grids[lev][mfi.index()];

                auto const& mask = fr_as_crse
                    ? coarse_mask->const_array(mfi)
                    : amrex::Array4<int const>();

                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                {
                    amrex::Box nbx = mfi.nodaltilebox(dir);

                    auto const& Dm = D_minus[dir].array(mfi);  // right-cell view
                    auto const& Dp = D_plus[dir].array(mfi);   // left-cell view

                    auto const& ff = fr_as_fine
                        ? flux_fine[lev][dir].array(mfi)
                        : amrex::Array4<amrex::Real>();
                    auto const& fc = fr_as_crse
                        ? flux_crse[lev][dir].array(mfi)
                        : amrex::Array4<amrex::Real>();

                    const int i_low  = grid_bx.smallEnd(dir);
                    const int i_high = grid_bx.bigEnd(dir) + 1;

                    amrex::ParallelFor(nbx,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        const int face_idx = (dir == 0) ? i : (dir == 1) ? j : k;

                        int left_is_fine  = 0;
                        int right_is_fine = 0;

                        if (fr_as_crse)
                        {
                            if (dir == 0)
                            {
                                left_is_fine  = mask(i-1,j,k);
                                right_is_fine = mask(i  ,j,k);
                            }
                            else
                            {
                                left_is_fine  = mask(i,j-1,k);
                                right_is_fine = mask(i,j  ,k);
                            }
                        }

                        for (int n = 0; n < ncomp; ++n)
                        {
                            //--------------------------------------------------
                            // COARSE REGISTER
                            //--------------------------------------------------
                            if (fr_as_crse)
                            {
                                if (left_is_fine == 0 && right_is_fine == 1)
                                {
                                    // Coarse cell is LEFT -> its right face.
                                    fc(i,j,k,n) = Dp(i,j,k,n);
                                }
                                else if (left_is_fine == 1 && right_is_fine == 0)
                                {
                                    // Coarse cell is RIGHT -> its left face.
                                    fc(i,j,k,n) = Dm(i,j,k,n);
                                }
                                else
                                {
                                    // Interior face: no reflux here. Writing the
                                    // zero here replaces a separate setVal pass.
                                    fc(i,j,k,n) = 0.0;
                                }
                            }

                            //--------------------------------------------------
                            // FINE REGISTER
                            //--------------------------------------------------
                            if (fr_as_fine)
                            {
                                if (face_idx == i_low)
                                {
                                    // Fine cell is RIGHT -> its left face.
                                    ff(i,j,k,n) = Dm(i,j,k,n);
                                }
                                else if (face_idx == i_high)
                                {
                                    // Fine cell is LEFT -> its right face.
                                    ff(i,j,k,n) = Dp(i,j,k,n);
                                }
                                else
                                {
                                    // Interior face: no reflux here.
                                    ff(i,j,k,n) = 0.0;
                                }
                            }
                        }
                    });
                }
            }
        }

        // Send the side-selected effective fluxes to the AMReX registers.
        if (fr_as_crse)
        {
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
            {
                const amrex::Real dA = (idim == 0) ? dy : dx;
                const amrex::Real scale = -dt*dA;
                fr_as_crse->CrseInit(flux_crse[lev][idim], idim, 0, 0, U_n.nComp(),
                                     scale, amrex::FluxRegister::COPY);
            }
        }

        if (fr_as_fine)
        {
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
            {
                const amrex::Real dA = (idim == 0) ? dy : dx;
                const amrex::Real scale = dt*dA;
                fr_as_fine->FineAdd(flux_fine[lev][idim], idim, 0, 0, U_n.nComp(),
                                    scale);
            }
        }
    }
}

