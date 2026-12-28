#ifndef POLYGONBC_H
#define POLYGONBC_H

/**
 * \file boundaries/PolygonBC.H
 * \brief Pure-geometry core for polygon boundary conditions.
 *
 * Design: plans/polygon-boundaries.md (P0).  Everything here is host-only
 * geometry built on ``amrex::Vector`` (the AMReX container).  The pure
 * algorithms stay usable from a plain C++ compiler with a minimal
 * ``AMReX_Config.H`` (see tests/polygonbc/run_test.sh).
 *
 * Two primitives:
 *  - `pointInPolygon`: even-odd ray casting, same semantics as SERGHEI's
 *    `geometry.h::isInsidePoly` (tests/refcodes/serghei/src/geometry.h:50),
 *    so the cross-check harness can compare like with like.
 *  - `edgeIntervals`: where a polygon clips a domain edge — the
 *    tangential intervals used later by the per-segment ghost fills
 *    (option C) and by the on-the-fly boundary-box predicate (§6).
 *
 * Plus `coverageFraction`, the sub-sampled cell-area coverage used by the
 * mask rasteriser (option B / P1) for sub-cell polygon edges.
 */

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace polygonbc {

struct Vertex
{
    amrex::Real x;
    amrex::Real y;
};

using Polygon = amrex::Vector<Vertex>;

/**
 * \brief Even-odd ray-casting point-in-polygon test.
 *
 * Boundary semantics match SERGHEI's `isInsidePoly` closely enough for cell
 * selection: points exactly on an edge are not well defined and the callers
 * (ghost fills, rasteriser) avoid them with an inward epsilon offset.
 */
inline bool pointInPolygon (const Polygon& poly, amrex::Real x, amrex::Real y)
{
    if (poly.size() < 3) { return false; }

    bool inside = false;
    amrex::Long const n = poly.size();
    for (amrex::Long i = 0, j = n - 1; i < n; j = i++) {
        amrex::Real const xi = poly[i].x;
        amrex::Real const yi = poly[i].y;
        amrex::Real const xj = poly[j].x;
        amrex::Real const yj = poly[j].y;
        if ((yi > y) != (yj > y) &&
            x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
    }
    return inside;
}

/** Domain-edge sides. Tangential coordinate: y for West/East, x for South/North. */
enum class EdgeSide { West = 0, East = 1, South = 2, North = 3 };

/**
 * \brief Tangential intervals on a domain edge where the polygon covers it.
 *
 * \param poly   polygon in physical coordinates.
 * \param side   which domain edge.
 * \param fixed  coordinate of the edge line (x for West/East, y for South/North).
 * \param lo,hi  extent of the edge along its tangential axis.
 * \param eps    inward offset used for the coverage test, so a polygon that
 *               ends exactly on the edge line still registers as covering it.
 *
 * Returns sorted, non-overlapping [t0, t1] intervals; empty if the polygon
 * does not touch the edge. Exact polygon/edge intersection points are
 * located by bisection between samples, so endpoints are accurate to
 * machine precision for axis-aligned edges crossed transversally.
 */
inline amrex::Vector<std::pair<amrex::Real,amrex::Real>> edgeIntervals
(const Polygon& poly, EdgeSide side, amrex::Real fixed,
 amrex::Real lo, amrex::Real hi, amrex::Real eps = amrex::Real(1e-9))
{
    amrex::Vector<std::pair<amrex::Real,amrex::Real>> out;
    if (poly.size() < 3 || hi <= lo) { return out; }

    auto covers = [&](amrex::Real t) -> bool {
        // evaluate eps INSIDE the domain so boundary-degenerate rays are safe
        switch (side) {
        case EdgeSide::West:  return pointInPolygon(poly, fixed + eps, t);
        case EdgeSide::East:  return pointInPolygon(poly, fixed - eps, t);
        case EdgeSide::South: return pointInPolygon(poly, t, fixed + eps);
        case EdgeSide::North: return pointInPolygon(poly, t, fixed - eps);
        }
        return false;
    };

    // sample the edge, collect contiguous covered runs, refine endpoints
    int const nsamp = 1024;
    amrex::Real const dt = (hi - lo) / nsamp;
    int i = 0;
    while (i <= nsamp) {
        amrex::Real const t = lo + i * dt;
        if (!covers(t)) { ++i; continue; }
        amrex::Real t0 = t;
        // walk to the end of the run
        int j = i;
        while (j < nsamp && covers(lo + (j + 1) * dt)) { ++j; }
        amrex::Real t1 = lo + j * dt;
        // refine the entering transition between i-1 and i
        if (i > 0) {
            amrex::Real a = t0 - dt, b = t0;
            for (int k = 0; k < 48; ++k) {
                amrex::Real const m = amrex::Real(0.5) * (a + b);
                if (covers(m)) { b = m; } else { a = m; }
            }
            t0 = b;
        }
        // refine the leaving transition between j and j+1
        if (j < nsamp) {
            amrex::Real a = t1, b = t1 + dt;
            for (int k = 0; k < 48; ++k) {
                amrex::Real const m = amrex::Real(0.5) * (a + b);
                if (covers(m)) { a = m; } else { b = m; }
            }
            t1 = a;
        }
        if (t1 > t0) { out.emplace_back(t0, t1); }
        i = j + 1;
    }
    return out;
}

/**
 * \brief Sub-sampled coverage fraction of a cell by the polygon.
 *
 * `nsub x nsub` midpoint samples; the returned value is in [0, 1]. The mask
 * rasteriser (P1) thresholds this (typically at 0.5) to decide NODATA; the
 * fraction is kept open so a porosity-style partial mask can reuse it later
 * (§7.3) without changing the interface.
 */
inline amrex::Real coverageFraction
(const Polygon& poly, amrex::Real x0, amrex::Real y0,
 amrex::Real x1, amrex::Real y1, int nsub = 8)
{
    if (poly.size() < 3 || nsub < 1) { return amrex::Real(0.0); }
    int const hits = nsub * nsub;
    int covered = 0;
    for (int a = 0; a < nsub; ++a) {
        amrex::Real const y = y0 + (y1 - y0) * (a + amrex::Real(0.5)) / nsub;
        for (int b = 0; b < nsub; ++b) {
            amrex::Real const x = x0 + (x1 - x0) * (b + amrex::Real(0.5)) / nsub;
            covered += pointInPolygon(poly, x, y) ? 1 : 0;
        }
    }
    return static_cast<amrex::Real>(covered) / hits;
}

} // namespace polygonbc

#endif // POLYGONBC_H