#ifndef BCFILL_H
#define BCFILL_H

#include <AMReX_BCRec.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_FilCC_C.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include <boundaries/SegmentBC.H>
#include <utils/Params.H>

/**
 * \file BCFill.H
 * \brief Map input-file boundary codes to AMReX ``BCType`` codes, per variable.
 *
 * The inputs file describes a boundary by what it *is* -- a wall or an open
 * boundary -- not by what AMReX must do to a ghost cell.  This header is the
 * translation layer, and it exists because the translation is not one mapping
 * but three: the same wall reflects depth evenly, normal momentum oddly (so
 * the velocity reverses) and tangential momentum evenly (so it does not).
 *
 * Only the domain extents get a BC here.  Interior features are not boundaries
 * in this sense: a NODATA cell is invalid *data*, not a face, so it is not
 * given a ``BCType``.
 */

/**
 * \brief Boundary kinds the inputs file can ask for.
 *
 * The numeric values are the codes written in ``phys.bc_*`` and are what
 * ``ScalarBC``, ``NormalBC`` and ``TangentialBC`` interpret.
 */
enum class ExternalBC : int
{
    Reflective,     ///< Wall: no normal flux.
    Transmissive    ///< Open: zero-gradient outflow (``foextrap``).
};

/**
 * \brief ``BCType`` for a scalar (depth, eta) at a face.
 * \param bc Input-file BC code (0 reflective, 1 transmissive).
 * \return ``reflect_even`` or ``foextrap``.
 *
 * ``reflect_even`` mirrors the ghost value, which leaves depth unchanged
 * across a wall -- the wall neither adds nor removes water.
 */
inline int ScalarBC(int bc)
{
    return static_cast<ExternalBC>(bc) == ExternalBC::Reflective ? amrex::BCType::reflect_even : amrex::BCType::foextrap;
}

/**
 * \brief ``BCType`` for the momentum component normal to the face.
 * \param bc Input-file BC code (0 reflective, 1 transmissive).
 * \return ``reflect_odd`` or ``foextrap``.
 *
 * ``reflect_odd`` mirrors with a sign flip: a ghost cell with the opposite
 * normal velocity is what makes the reconstructed face velocity zero, i.e. a
 * wall.  Using ``reflect_even`` here instead is the classic way to get a
 * boundary that looks like a wall in the depth field and leaks momentum.
 */
inline int NormalBC(int bc)
{
    return static_cast<ExternalBC>(bc) == ExternalBC::Reflective ? amrex::BCType::reflect_odd : amrex::BCType::foextrap;
}

/**
 * \brief ``BCType`` for the momentum component tangential to the face.
 * \param bc Input-file BC code (0 reflective, 1 transmissive).
 * \return ``reflect_even`` or ``foextrap``.
 *
 * Tangential momentum is mirrored without a sign flip, so a wall is free-slip
 * (the opposite of a no-slip wall, which would be ``reflect_odd``).  Free-slip
 * is the only wall this solver offers: there is no bed-friction model to make a
 * no-slip wall meaningful, so the tangential ghost value stays as it was.
 */
inline int TangentialBC(int bc)
{
    return static_cast<ExternalBC>(bc) == ExternalBC::Reflective ? amrex::BCType::reflect_even : amrex::BCType::foextrap;
}

/**
 * \brief Fill the ``BCRec`` for a scalar variable from the run's BC codes.
 * \param bc        Destination record for one component.
 * \param bc_params Per-face codes from ``phys.bc_*``.
 */
inline void SetScalarBC(amrex::BCRec& bc, BCParams& bc_params)
{
    bc.setLo(0, ScalarBC(bc_params.lo_bc[0]));
    bc.setHi(0, ScalarBC(bc_params.hi_bc[0]));
#if (AMREX_SPACEDIM >= 2)
    bc.setLo(1, ScalarBC(bc_params.lo_bc[1]));
    bc.setHi(1, ScalarBC(bc_params.hi_bc[1]));
#endif
}

/**
 * \brief Fill the ``BCRec`` for x-momentum.
 * \param bc        Destination record.
 * \param bc_params Per-face codes from ``phys.bc_*``.
 *
 * ``hu`` is normal to the x faces and tangential to the y faces, so the two
 * pairs of faces need different codes from the same input setting.
 */
inline void SetXVelocityBC(amrex::BCRec& bc, BCParams& bc_params)
{
    bc.setLo(0, NormalBC(bc_params.lo_bc[0]));
    bc.setHi(0, NormalBC(bc_params.hi_bc[0]));
#if (AMREX_SPACEDIM >= 2)
    bc.setLo(1, TangentialBC(bc_params.lo_bc[1]));
    bc.setHi(1, TangentialBC(bc_params.hi_bc[1]));
#endif
}

/**
 * \brief Fill the ``BCRec`` for y-momentum.
 * \param bc        Destination record.
 * \param bc_params Per-face codes from ``phys.bc_*``.
 *
 * The mirror image of ``SetXVelocityBC``: tangential in x, normal in y.
 */
inline void SetYVelocityBC(amrex::BCRec& bc, BCParams& bc_params)
{
    bc.setLo(0, TangentialBC(bc_params.lo_bc[0]));
    bc.setHi(0, TangentialBC(bc_params.hi_bc[0]));
#if (AMREX_SPACEDIM >= 2)
    bc.setLo(1, NormalBC(bc_params.lo_bc[1]));
    bc.setHi(1, NormalBC(bc_params.hi_bc[1]));
#endif
}

namespace hydro_bc
{

/**
 * \brief Device-side handle for the polygon segment map (P2).
 *
 * Bundles the device copy of the ``SegmentMap`` with the physical frame the
 * fill kernel needs to turn a ghost index into a tangential coordinate.
 * A null \p d_map disables the segment path entirely and the fill falls
 * back to the uniform ``BCRec`` behaviour (byte-identical to the pre-P2
 * kernel).
 */
struct SegmentCtx
{
    SegmentMap const* d_map = nullptr; ///< Device-resident map; nullptr = off.
    amrex::Real xlo = amrex::Real(0.0); ///< Physical x of the domain lower corner.
    amrex::Real ylo = amrex::Real(0.0); ///< Physical y of the domain lower corner.
    amrex::Real dx  = amrex::Real(1.0); ///< Cell size in x.
    amrex::Real dy  = amrex::Real(1.0); ///< Cell size in y.
};

/**
 * \brief Apply the segment BC to one single-side ghost cell, if covered.
 *
 * Looks the ghost's tangential coordinate up in the segment map and fills
 * the cell from the mirror interior cell according to the segment kind:
 *
 * - ``FixedH`` (2): component 0 (h / eta) takes the segment value, the
 *   remaining components are foextrapped;
 * - ``Transmissive`` (1): every component is foextrapped;
 * - ``Reflective`` (0): component 0 and the tangential momentum mirror
 *   evenly, the momentum normal to the edge mirrors oddly (a free-slip
 *   wall) -- identical to what ``FilccCell`` does for the uniform code 0.
 *
 * The mirror cell along the single outside direction is always valid: the
 * other coordinates lie inside \p gdomain because the cell lies outside in
 * exactly one direction.  Uncovered cells return false and keep the
 * ``FilccCell`` result, so a polygon that clips only part of an edge leaves
 * the rest of the edge (and both corners of the clip) on the uniform path.
 *
 * \return true if a segment covered the cell and filled it.
 */
AMREX_GPU_DEVICE
inline bool fillSegmentGhost (amrex::IntVect const& iv,
                              amrex::Array4<amrex::Real> const& fab,
                              int dcomp, int ncomp,
                              amrex::Box const& gdomain,
                              SegmentCtx const& ctx)
{
    // The single direction this cell lies outside in (nout == 1 at the call
    // site); sides follow polygonbc::EdgeSide: 0 W, 1 E, 2 S, 3 N.
    int outdir = -1;
    if (iv[0] < gdomain.smallEnd(0) || iv[0] > gdomain.bigEnd(0)) { outdir = 0; }
    if (iv[1] < gdomain.smallEnd(1) || iv[1] > gdomain.bigEnd(1)) { outdir = 1; }
    if (outdir < 0) { return false; }

    int const side = (outdir == 0)
        ? (iv[0] < gdomain.smallEnd(0) ? 0 : 1)
        : (iv[1] < gdomain.smallEnd(1) ? 2 : 3);

    // Tangential coordinate of the ghost cell centre, physical frame.
    amrex::Real const t = (outdir == 0)
        ? (ctx.ylo + (iv[1] + amrex::Real(0.5)) * ctx.dy)
        : (ctx.xlo + (iv[0] + amrex::Real(0.5)) * ctx.dx);

    // Linear scan over this side's range; one segment per clipped run.
    const BCSegment* seg = nullptr;
    for (int s = ctx.d_map->beg[side]; s < ctx.d_map->end[side]; ++s) {
        const BCSegment& cand = ctx.d_map->segs[s];
        if (t >= cand.t0 && t <= cand.t1) { seg = &cand; break; }
    }
    if (seg == nullptr) { return false; }

    // Mirror index along the outside direction: ghost at lo-1 mirrors to lo,
    // ghost at lo-2 to lo+1, and analogously on the hi side.
    int const lo  = gdomain.smallEnd(outdir);
    int const hi  = gdomain.bigEnd(outdir);
    int const idx = iv[outdir];
    amrex::IntVect mir = iv;
    mir[outdir] = (idx < lo) ? (2 * lo - 1 - idx) : (2 * hi + 1 - idx);

    int const kind = seg->kind;
    if (kind == static_cast<int>(BCKind::FixedH)) {
        for (int c = 0; c < ncomp; ++c) {
            fab(iv, dcomp + c) = (c == 0) ? seg->value : fab(mir, dcomp + c);
        }
    } else if (kind == static_cast<int>(BCKind::Transmissive)) {
        for (int c = 0; c < ncomp; ++c) {
            fab(iv, dcomp + c) = fab(mir, dcomp + c);
        }
    } else {
        // Reflective (and any unknown kind, which defaults to the wall):
        // even mirror everywhere except the momentum normal to this edge.
        int const normal_comp = (outdir == 0) ? 1 : 2; // hu on x faces, hv on y
        for (int c = 0; c < ncomp; ++c) {
            amrex::Real const v = fab(mir, dcomp + c);
            fab(iv, dcomp + c) = (c == normal_comp) ? -v : v;
        }
    }
    return true;
}

/**
 * \brief Fill the ghosts of one FAB that lie outside \p gdomain.
 *
 * ``amrex::FilccCell`` applies the ``foextrap`` / ``hoextrap`` /
 * ``reflect_even`` / ``reflect_odd`` rules to a single cell and reads only
 * cells that are already valid *inside* the domain in every direction it does
 * not itself extrapolate along.  A corner cell therefore has to be filled
 * after the faces: it reads its neighbour on the face, which is itself a ghost
 * cell.  Splitting the launch by the number of directions a cell lies outside
 * in reproduces that ordering without building AMReX's face/edge/corner box
 * lists, and each launch is still one kernel.
 *
 * With a segment map attached (P2), single-side ghost cells covered by a
 * polygon segment take the segment's BC instead (``fillSegmentGhost``);
 * uncovered cells and corners keep the ``FilccCell`` result.  With no map the
 * kernel is unchanged.
 *
 * \param bx      Grown valid box of the FAB; the whole box is scanned, and
 *                cells inside \p gdomain return immediately.
 * \param fab     Destination array.
 * \param gdomain Domain grown by \c nghost in the periodic directions, i.e.
 *                the region that is already filled by ``FillBoundary``.
 * \param d_bc    Device copy of the per-component ``BCRec`` set, already
 *                offset by \c bccomp.
 * \param dcomp   First destination component.
 * \param ncomp   Number of components to fill.
 * \param ctx     Polygon segment handle; default-constructed = no segments.
 */
inline void fill_fab_ghosts (amrex::Box const& bx,
                             amrex::Array4<amrex::Real> const& fab,
                             amrex::Box const& gdomain,
                             amrex::BCRec const* d_bc,
                             int dcomp, int ncomp,
                             SegmentCtx const& ctx = SegmentCtx{})
{
    for (int nout = 1; nout <= AMREX_SPACEDIM; ++nout)
    {
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
            int outside = 0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (iv[d] < gdomain.smallEnd(d) || iv[d] > gdomain.bigEnd(d)) {
                    ++outside;
                }
            }
            if (outside != nout) { return; }

#if (AMREX_SPACEDIM == 2)
            // Polygon segments override the uniform BC on clipped edge parts;
            // corners (nout == 2) keep the FilccCell ordering fallback.
            if (ctx.d_map != nullptr && nout == 1 &&
                fillSegmentGhost(iv, fab, dcomp, ncomp, gdomain, ctx)) {
                return;
            }
#endif
            amrex::FilccCell{}(iv, fab, dcomp, ncomp, gdomain, d_bc, 0);
        });
    }
}

} // namespace hydro_bc

/**
 * \brief Cached, per-level physical boundary filler.
 *
 * One instance per AMR level and per variable group (conserved state, free
 * surface, terrain), built when the level is created and reused for every
 * ``FillPatch`` afterwards.  It plays the role of AMReX's
 * ``PhysBCFunct<GpuBndryFuncFab<...>>``, which ``FillPatchSingleLevel`` /
 * ``FillPatchTwoLevels`` / ``InterpFromCoarseLevel`` call as
 * ``bc(mf, dcomp, ncomp, nghost, time, bccomp)``.
 *
 * Reimplementing that one entry point is what makes the caching worthwhile.
 * The AMReX functor is only a shell around a per-FAB device call, and that
 * call copies the ``BCRec`` set to the GPU through an ``AsyncArray`` *for
 * every FAB of every fill*, then launches a kernel whose user hook exists
 * solely to fill ``ext_dir`` cells.  This solver never uses ``ext_dir`` -- the
 * whole physical BC is the ``BCRec`` codes produced by ``ScalarBC`` /
 * ``NormalBC`` / ``TangentialBC`` -- so both costs are pure overhead:
 *
 * - the ``BCRec`` set is copied to the device **once**, in the constructor;
 * - the fill is ``amrex::FilccCell`` alone, with no ``ext_dir`` hook;
 * - a fill allocates nothing and touches no host-to-device path.
 *
 * Only the domain extent is handled here.  Interior features are not
 * boundaries: a NODATA cell is invalid *data*, not a face, so it gets no
 * ``BCType`` (see the file comment).
 */
class HydroPhysBC
{
public:
    HydroPhysBC() = default;

    /**
     * \brief Build the cached filler for one level.
     * \param geom Geometry of the level the fill applies to.
     * \param bcs  Per-component ``BCRec`` set for this variable group.
     */
    HydroPhysBC(const amrex::Geometry& geom, const amrex::Vector<amrex::BCRec>& bcs)
        : m_geom(geom)
    {
        copy_bcs(bcs);
    }

    /// Rebuild in place; used when a level is remade at a new resolution.
    void define(const amrex::Geometry& geom, const amrex::Vector<amrex::BCRec>& bcs)
    {
        m_geom = geom;
        copy_bcs(bcs);
    }

    /**
     * \brief Attach the polygon segment map (P2); an empty map detaches.
     *
     * The map is copied to the device once, like the ``BCRec`` set.  The
     * physical frame the fill kernel needs (cell sizes, lower corner) comes
     * from the geometry already installed by ``define``, so the segments and
     * the polygons must describe the same domain -- which they do by
     * construction: both are read against the HDF5 physical domain.
     */
    void set_segments(const hydro_bc::SegmentMap& map)
    {
        if (map.nseg == 0) {
            m_d_segs.resize(0);
            return;
        }
        m_d_segs.resize(1);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, &map, &map + 1, m_d_segs.begin());
    }

    /**
     * \brief Fill the physical-boundary ghosts of \p mf.
     *
     * Signature dictated by ``amrex::FillPatchSingleLevel`` and friends.
     *
     * \param mf     Destination MultiFab; only its own grown boxes are read.
     * \param dcomp  First destination component.
     * \param ncomp  Number of components to fill.
     * \param nghost Ghost width to fill; must not exceed \p mf's own ghosts.
     * \param time   Ignored: the BCs here are all stationary.
     * \param bccomp First entry of the cached ``BCRec`` set to use.
     */
    void operator()(amrex::MultiFab& mf, int dcomp, int ncomp,
                    const amrex::IntVect& nghost, amrex::Real time, int bccomp)
    {
        if (m_d_bcs.empty() || m_geom.isAllPeriodic()) { return; }

        BL_PROFILE("HydroPhysBC::()");

        AMREX_ASSERT(nghost.allLE(mf.nGrowVect()));

        // No early return for nghost == 0: InterpFromCoarseLevel builds its
        // coarse patch with no ghosts and leaves the cells that stick out of
        // the domain as NaN, expecting exactly this call to fill them.
        const amrex::Box& domain = amrex::convert(m_geom.Domain(), mf.boxArray().ixType());
        amrex::Box gdomain = domain;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (m_geom.isPeriodic(d)) { gdomain.grow(d, nghost[d]); }
        }

        amrex::BCRec const* d_bc = m_d_bcs.data() + bccomp;

        // Segment handle for the polygon path (P2); empty map = null, which
        // keeps the fill on the uniform FilccCell path.
        hydro_bc::SegmentCtx ctx;
        if (!m_d_segs.empty()) {
            ctx.d_map = m_d_segs.data();
            ctx.xlo = m_geom.ProbLo(0);
            ctx.dx  = m_geom.CellSize(0);
#if (AMREX_SPACEDIM >= 2)
            ctx.ylo = m_geom.ProbLo(1);
            ctx.dy  = m_geom.CellSize(1);
#endif
        }

        for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = amrex::grow(mfi.validbox(), nghost);
            if (gdomain.contains(bx)) { continue; }

            amrex::FArrayBox& dest = mf[mfi];
            hydro_bc::fill_fab_ghosts(bx, dest.array(), gdomain, d_bc, dcomp, ncomp, ctx);
        }
    }

    /// Whether a geometry and a ``BCRec`` set have been installed.
    [[nodiscard]] bool is_defined() const noexcept { return !m_d_bcs.empty(); }

private:
    /**
     * \brief Upload \p bcs to the cached device copy.
     *
     * Must be a memcpy, not ``PODVector::assign``: with an arena allocator
     * ``assign`` launches a device kernel doing ``dst[i] = src[i]`` and reads
     * \p bcs through a raw host pointer, which is an illegal access.  This runs
     * once per level, so a blocking copy is the right price.
     */
    void copy_bcs (const amrex::Vector<amrex::BCRec>& bcs)
    {
        m_d_bcs.resize(bcs.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, bcs.begin(), bcs.end(), m_d_bcs.begin());
    }

    amrex::Geometry m_geom;                        ///< Level this filler belongs to.
    amrex::Gpu::DeviceVector<amrex::BCRec> m_d_bcs; ///< Device copy, written once.
    amrex::Gpu::DeviceVector<hydro_bc::SegmentMap> m_d_segs; ///< Polygon segment map (P2), empty = no segments.
};

#endif