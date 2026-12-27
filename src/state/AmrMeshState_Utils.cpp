#include <state/AmrMeshState.H>
#include <io/CheckpointerContext.H>
#include <utils/Logging.H>
#include <AMReX_Algorithm.H>   // amrex::almostEqual
#include <limits>
#include <memory>
#include <sstream>


void AmrMeshState::GetTerrainData(int lev, amrex::Real time, amrex::Vector<amrex::MultiFab*>& data, amrex::Vector<amrex::Real>& datatime) {
    data.clear();
    datatime.clear();
    data.push_back(&DynamicTerrain[lev]);
    datatime.push_back(t_new[lev]);
}

void AmrMeshState::GetEtaData(int lev, amrex::Real time, amrex::Vector<amrex::MultiFab*>& data, amrex::Vector<amrex::Real>& datatime) {
    data.clear();
    datatime.clear();

    // Time selector, faithful to the AMReX reference (Tests/Amr/Advection_AmrCore,
    // Source/AmrCoreAdv.cpp GetData): almostEqual is RELATIVE
    // (|x-y| <= eps*|x+y|*ulp), so it matches only genuine step endpoints.
    // A level that owns a single time level carries the creation sentinel
    // t_old = t_new - 1.e200; there the t_new test wins and the sentinel never
    // enters arithmetic (|x-y| = 1.e200 can never satisfy the test).
    // The previous window (t_new-t_old)*1.e-3 turned that sentinel into a
    // 1.e197 tolerance, which matched every request and made the branches
    // below unreachable.
    if (amrex::almostEqual(time, t_new[lev], 5))
    {
        // η(t_new) = h(U_new) + z, derived on demand (Rule R2)
        DeriveEtaFrom(lev, U_new[lev], EtaScratchNew[lev]);
        data.push_back(&EtaScratchNew[lev]);
        datatime.push_back(t_new[lev]);
    }
    else if (amrex::almostEqual(time, t_old[lev], 5))
    {
        // η(t_old) = h(U_old) + z, derived on demand (Rule R2)
        DeriveEtaFrom(lev, U_old[lev], EtaScratchOld[lev]);
        data.push_back(&EtaScratchOld[lev]);
        datatime.push_back(t_old[lev]);
    }
    else
    {
        // Blend pair: both surfaces derived from their own U
        DeriveEtaFrom(lev, U_old[lev], EtaScratchOld[lev]);
        DeriveEtaFrom(lev, U_new[lev], EtaScratchNew[lev]);
        data.push_back(&EtaScratchOld[lev]);
        data.push_back(&EtaScratchNew[lev]);
        datatime.push_back(t_old[lev]);
        datatime.push_back(t_new[lev]);
    }
}


void AmrMeshState::GetData(int lev, amrex::Real time, amrex::Vector<amrex::MultiFab*>& data, amrex::Vector<amrex::Real>& datatime) {
    data.clear();
    datatime.clear();

    if (amrex::almostEqual(time, t_new[lev], 5))
    {
        data.push_back(&U_new[lev]);
        datatime.push_back(t_new[lev]);
    }
    else if (amrex::almostEqual(time, t_old[lev], 5))
    {
        data.push_back(&U_old[lev]);
        datatime.push_back(t_old[lev]);
    }
    else
    {
        data.push_back(&U_old[lev]);
        data.push_back(&U_new[lev]);
        datatime.push_back(t_old[lev]);
        datatime.push_back(t_new[lev]);
    }
}

void AmrMeshState::WritePlotfile(int iteration, amrex::Real time) {
    BL_PROFILE("AmrMeshState::WritePlotfile");

    IO->WritePlotfile(
        U_new, DynamicTerrain,
        iteration, time,
        Geom(), refRatio(),
        finestLevel()
    );
}

void AmrMeshState::WriteCheckpoint() {
    BL_PROFILE("AmrMeshState::WriteCheckpoint");

    IO->WriteCheckpoint(GetCheckpointerContext(), istep[0]);
}


SolverContext AmrMeshState::GetSolverContext()
{
    return
    {

        //==========================================================================
        // Simulation state
        //==========================================================================
        
        U_new,
        U_old,
        Eta,
        DynamicTerrain,

        //==========================================================================
        // Time stamps
        //==========================================================================

        t_new,
        t_old,

        //==========================================================================
        // Mesh hierarchy
        //==========================================================================

        Geom(),
        grids,
        dmap,
        [this](int lev) { return refRatio(lev); },

        //==========================================================================
        // Boundary conditions
        //==========================================================================

        U_bcs,
        Terrain_bcs,
        Eta_bcs, 

        //==========================================================================
        // Refluxing
        //==========================================================================

        flux_reg,

        static_cast<bool>(amr_p.do_reflux),
        finestLevel(),

        //==========================================================================
        // Mesh services
        //==========================================================================

        [this](
            int lev,
            amrex::Real time,
            amrex::MultiFab& mf,
            const amrex::Vector<amrex::BCRec>& bc,
            int icomp,
            int ncomp)
        {
            FillPatch(lev,time,mf,bc,icomp,ncomp);
        },

        [this](
            int lev,
            amrex::Real time,
            amrex::MultiFab& mf,
            const amrex::Vector<amrex::BCRec>& bc,
            int icomp,
            int ncomp)
        {
            FillPatchTerrain(lev,time,mf,bc,icomp,ncomp);
        },

        [this](
            int lev,
            amrex::Real time,
            amrex::MultiFab& mf,
            const amrex::Vector<amrex::BCRec>& bc,
            int icomp,
            int ncomp)
        {
            FillPatchEta(lev,time,mf,bc,icomp,ncomp);
        },

        [](const amrex::MultiFab& mf,
           const amrex::BoxArray& ba,
           const amrex::IntVect& rr,
           int ngrow,
           int blocking)
        {
            return makeFineMask(mf, ba, rr, ngrow, blocking);
        }
    };
}

CheckpointerContext AmrMeshState::GetCheckpointerContext()
{
    return {
        U_new, U_old, DynamicTerrain,
        grids, dmap,
        dt, t_new, t_old,
        finestLevel(), istep[0], istep
    };
}

/* ------------------------------------------------------------------ */
/*  ComputeMassDiagnostics — mass & momentum conservation check across */
/*  all AMR levels. Outputs to stdout via LOG(INFO).                   */
/*  Each rank computes its local contribution; MPI-reduce gives global.*/
/*                                                                     */
/*  Conserved quantities (over valid fluid cells only):                */
/*    Mass        = integral(h * dA)                                   */
/*    Momentum_x  = integral(hu * dA)                                  */
/*    Momentum_y  = integral(hv * dA)                                  */
/*    Kinetic_E   = integral(0.5*(hu^2+hv^2)/h * dA)                  */
/*  (NODATA cells where terrain mask == -9999 are excluded).           */
/* ------------------------------------------------------------------ */
void AmrMeshState::ComputeMassDiagnostics(amrex::Real time, int iteration)
{
    BL_PROFILE("AmrMeshState::ComputeMassDiagnostics");

    constexpr amrex::Real nodata_val = -9999.0;

    // Per-level local accumulators
    struct LevelStats {
        amrex::Real mass = 0.0;
        amrex::Real mom_x = 0.0;
        amrex::Real mom_y = 0.0;
        amrex::Real ke = 0.0;
        amrex::Real min_h = std::numeric_limits<amrex::Real>::max();
    };
    amrex::Vector<LevelStats> local_stats(finestLevel() + 1);

    for (int lev = 0; lev <= finestLevel(); ++lev)
    {
        // Skip levels that haven't been allocated yet
        if (U_new[lev].boxArray().empty() || DynamicTerrain[lev].boxArray().empty()) {
            continue;
        }

        const amrex::Geometry& g = Geom()[lev];
        const amrex::Real dx = g.CellSize(0);
        const amrex::Real dy = g.CellSize(1);
        const amrex::Real dA = dx * dy;

        // A coarse level still stores its full grid, including cells that
        // have finer children.  Skip those covered cells so the totals are a
        // composite integral (each physical cell counted once) rather than a
        // sum over overlapping levels.
        const bool has_fine = (lev < finestLevel() && !grids[lev + 1].empty());
        std::unique_ptr<amrex::iMultiFab> fine_mask;
        if (has_fine) {
            fine_mask = std::make_unique<amrex::iMultiFab>(
                amrex::makeFineMask(U_new[lev], grids[lev + 1], refRatio(lev), 0, 1));
        }

        // Accumulate over all boxes at this level
        for (amrex::MFIter mfi(U_new[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& vb = mfi.validbox();
            const auto u_arr        = U_new[lev].array(mfi);
            const auto terrain_arr  = DynamicTerrain[lev].array(mfi);
            const auto mask_arr     = has_fine
                ? fine_mask->const_array(mfi)
                : amrex::Array4<int const>();

            using ReduceTuple = amrex::GpuTuple<
                amrex::Real,   // mass
                amrex::Real,   // mom_x
                amrex::Real,   // mom_y
                amrex::Real,   // kinetic energy
                amrex::Real    // min_h
            >;

            amrex::ReduceOps<
                amrex::ReduceOpSum,   // mass
                amrex::ReduceOpSum,   // mom_x
                amrex::ReduceOpSum,   // mom_y
                amrex::ReduceOpSum,   // kinetic energy
                amrex::ReduceOpMin    // min_h
            > reduce_op;
            amrex::ReduceData<
                amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real
            > reduce_data(reduce_op);

            reduce_op.eval(vb, reduce_data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
            {
                amrex::Real h  = u_arr(i, j, k, 0);          // water depth
                amrex::Real hu = u_arr(i, j, k, 1);          // x-momentum
                amrex::Real hv = u_arr(i, j, k, 2);          // y-momentum
                int is_nodata = (terrain_arr(i, j, k, 1) == nodata_val) ? 1 : 0;
                int covered   = has_fine ? mask_arr(i, j, k) : 0;

                amrex::Real s_mass = 0.0;
                amrex::Real s_mx   = 0.0;
                amrex::Real s_my   = 0.0;
                amrex::Real s_ke   = 0.0;
                amrex::Real min_h  = std::numeric_limits<amrex::Real>::max();

                if (covered == 0 && is_nodata == 0 && h > 0.0) {
                    s_mass = h * dA;
                    s_mx   = hu * dA;
                    s_my   = hv * dA;
                    s_ke   = 0.5 * (hu * hu + hv * hv) / h * dA;
                    min_h  = h;
                }

                return {s_mass, s_mx, s_my, s_ke, min_h};
            });

            auto result = reduce_data.value();
            local_stats[lev].mass     += amrex::get<0>(result);
            local_stats[lev].mom_x    += amrex::get<1>(result);
            local_stats[lev].mom_y    += amrex::get<2>(result);
            local_stats[lev].ke       += amrex::get<3>(result);
            local_stats[lev].min_h    = amrex::min(local_stats[lev].min_h, amrex::get<4>(result));
        }
    }

    // MPI reduce across all ranks
    for (int lev = 0; lev <= finestLevel(); ++lev) {
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mass,     1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mom_x,    1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mom_y,    1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].ke,       1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealMin(&local_stats[lev].min_h,    1, amrex::ParallelDescriptor::IOProcessorNumber());
    }

    // IO processor prints diagnostics
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::Real tot_mass = 0.0, tot_mx = 0.0, tot_my = 0.0, tot_ke = 0.0;
        amrex::Real g_min_h = std::numeric_limits<amrex::Real>::max();
        for (int lev = 0; lev <= finestLevel(); ++lev) {
            tot_mass  += local_stats[lev].mass;
            tot_mx    += local_stats[lev].mom_x;
            tot_my    += local_stats[lev].mom_y;
            tot_ke    += local_stats[lev].ke;
            g_min_h   = amrex::min(g_min_h, local_stats[lev].min_h);
        }

        LOG_STREAM(INFO) << "[Conservation] t=" << time
                         << "  iter=" << iteration
                         << "  mass=" << tot_mass
                         << "  px=" << tot_mx
                         << "  py=" << tot_my
                         << "  KE=" << tot_ke
                         << "  min_h=" << g_min_h;

        // Report conservation error if initial values are stored.  Momentum
        // and kinetic energy start at exactly zero for a fluid at rest; a
        // percentage against a zero baseline is inf/nan, so those components
        // are reported as absolute changes when the baseline vanishes.
        if (initial_mass_stored && tot_mass > 0.0) {
            constexpr amrex::Real baseline_tol = 1.0e-12;
            const amrex::Real err_mass = (tot_mass - initial_mass) / initial_mass * 100.0;

            auto format_change = [baseline_tol](amrex::Real now, amrex::Real base) {
                std::ostringstream os;
                os.precision(10);
                if (std::abs(base) > baseline_tol) {
                    os << (now - base) / base * 100.0 << "%";
                } else {
                    os << (now - base) << "(abs)";
                }
                return os.str();
            };

            LOG_STREAM(INFO) << "[Conservation error] dMass=" << err_mass << "%"
                             << "  dPx=" << format_change(tot_mx, initial_mom_x)
                             << "  dPy=" << format_change(tot_my, initial_mom_y)
                             << "  dKE=" << format_change(tot_ke, initial_ke);
        }
    }
}

/* ------------------------------------------------------------------ */
/*  StoreInitialMassMomentum — compute and store baseline totals at   */
/*  t=0 so that ComputeMassDiagnostics can report conservation error. */
/* ------------------------------------------------------------------ */
void AmrMeshState::StoreInitialMassMomentum()
{
    BL_PROFILE("AmrMeshState::StoreInitialMassMomentum");

    constexpr amrex::Real nodata_val = -9999.0;

    struct LevelStats {
        amrex::Real mass = 0.0;
        amrex::Real mom_x = 0.0;
        amrex::Real mom_y = 0.0;
        amrex::Real ke = 0.0;
    };
    amrex::Vector<LevelStats> local_stats(finestLevel() + 1);

    for (int lev = 0; lev <= finestLevel(); ++lev)
    {
        if (U_new[lev].boxArray().empty() || DynamicTerrain[lev].boxArray().empty()) {
            continue;
        }

        const amrex::Geometry& g = Geom()[lev];
        const amrex::Real dx = g.CellSize(0);
        const amrex::Real dy = g.CellSize(1);
        const amrex::Real dA = dx * dy;

        // Match ComputeMassDiagnostics: count only cells not covered by the
        // next finer level so the baseline is the composite integral.
        const bool has_fine = (lev < finestLevel() && !grids[lev + 1].empty());
        std::unique_ptr<amrex::iMultiFab> fine_mask;
        if (has_fine) {
            fine_mask = std::make_unique<amrex::iMultiFab>(
                amrex::makeFineMask(U_new[lev], grids[lev + 1], refRatio(lev), 0, 1));
        }

        for (amrex::MFIter mfi(U_new[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& vb = mfi.validbox();
            const auto u_arr     = U_new[lev].array(mfi);
            const auto terrain_arr = DynamicTerrain[lev].array(mfi);
            const auto mask_arr  = has_fine
                ? fine_mask->const_array(mfi)
                : amrex::Array4<int const>();

            using ReduceTuple = amrex::GpuTuple<
                amrex::Real, amrex::Real, amrex::Real, amrex::Real
            >;

            amrex::ReduceOps<
                amrex::ReduceOpSum, amrex::ReduceOpSum,
                amrex::ReduceOpSum, amrex::ReduceOpSum
            > reduce_op;
            amrex::ReduceData<
                amrex::Real, amrex::Real, amrex::Real, amrex::Real
            > reduce_data(reduce_op);

            reduce_op.eval(vb, reduce_data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
            {
                amrex::Real h  = u_arr(i, j, k, 0);
                amrex::Real hu = u_arr(i, j, k, 1);
                amrex::Real hv = u_arr(i, j, k, 2);
                int is_nodata = (terrain_arr(i, j, k, 1) == nodata_val) ? 1 : 0;
                int covered   = has_fine ? mask_arr(i, j, k) : 0;

                amrex::Real s_mass = 0.0;
                amrex::Real s_mx   = 0.0;
                amrex::Real s_my   = 0.0;
                amrex::Real s_ke   = 0.0;

                if (covered == 0 && is_nodata == 0 && h > 0.0) {
                    s_mass = h * dA;
                    s_mx   = hu * dA;
                    s_my   = hv * dA;
                    s_ke   = 0.5 * (hu * hu + hv * hv) / h * dA;
                }

                return {s_mass, s_mx, s_my, s_ke};
            });

            auto result = reduce_data.value();
            local_stats[lev].mass += amrex::get<0>(result);
            local_stats[lev].mom_x += amrex::get<1>(result);
            local_stats[lev].mom_y += amrex::get<2>(result);
            local_stats[lev].ke   += amrex::get<3>(result);
        }
    }

    // MPI reduce
    for (int lev = 0; lev <= finestLevel(); ++lev) {
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mass, 1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mom_x, 1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].mom_y, 1, amrex::ParallelDescriptor::IOProcessorNumber());
        amrex::ParallelDescriptor::ReduceRealSum(&local_stats[lev].ke,   1, amrex::ParallelDescriptor::IOProcessorNumber());
    }

    // IO processor accumulates global totals and stores them
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::Real tot_mass = 0.0, tot_mx = 0.0, tot_my = 0.0, tot_ke = 0.0;
        for (int lev = 0; lev <= finestLevel(); ++lev) {
            tot_mass += local_stats[lev].mass;
            tot_mx   += local_stats[lev].mom_x;
            tot_my   += local_stats[lev].mom_y;
            tot_ke   += local_stats[lev].ke;
        }

        initial_mass  = tot_mass;
        initial_mom_x = tot_mx;
        initial_mom_y = tot_my;
        initial_ke    = tot_ke;
        initial_mass_stored = true;

        LOG_STREAM(INFO) << "[Initial] mass=" << initial_mass
                         << "  px=" << initial_mom_x
                         << "  py=" << initial_mom_y
                         << "  KE=" << initial_ke;
    }

    // Broadcast stored values to all ranks so every rank has the baseline
    amrex::ParallelDescriptor::Bcast(&initial_mass,  1, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::ParallelDescriptor::Bcast(&initial_mom_x, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::ParallelDescriptor::Bcast(&initial_mom_y, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::ParallelDescriptor::Bcast(&initial_ke,    1, amrex::ParallelDescriptor::IOProcessorNumber());
    initial_mass_stored = true;  // every rank reaches here after the function runs
}