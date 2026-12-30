#ifndef SEGMENTBC_H
#define SEGMENTBC_H

/**
 * \file boundaries/SegmentBC.H
 * \brief Polygon boundary segments: types, flat map, build + lookup (P2).
 *
 * Design: plans/polygon-boundaries.md §4 (option C).  A polygon clips parts
 * of the domain edges; each clipped run becomes a \c BCSegment carrying the
 * tangential interval and the BC kind to apply there.  The per-level ghost
 * fills (``BCFill.H``) consult the map for single-side ghost cells and
 * override the uniform ``BCRec`` behaviour on the covered parts; everything
 * else -- uncovered parts, corners -- keeps the uniform path.
 *
 * The geometry and the map mechanics stay unit-testable with a plain
 * compiler and a minimal ``AMReX_Config.H`` (``tests/polygonbc/``); the
 * device-side fill lives in ``BCFill.H`` where the AMReX qualifiers are
 * available.  ``SegmentMap`` is a fixed-capacity POD so it can be memcpy'd
 * to the device once per level and read from kernels unchanged.
 */

#include "boundaries/PolygonBC.H"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hydro_bc
{

/**
 * \brief Boundary kinds a segment can carry.
 *
 * Values 0 and 1 match ``ExternalBC`` (BCFill.H) so a segment of either kind
 * reproduces the uniform-BC behaviour of the same code; 2 is the new one.
 */
enum class BCKind : int
{
    Reflective  = 0,  ///< Wall: depth mirrors evenly, normal momentum oddly.
    Transmissive = 1, ///< Open: zero-gradient outflow (all components foextrap).
    FixedH      = 2,  ///< Dirichlet depth: ghost h = value, momenta foextrap.
};

/**
 * \brief One clipped run of a domain edge.
 *
 * POD on purpose: the whole map is copied to the device verbatim.
 * \param side Domain edge: 0 = West, 1 = East, 2 = South, 3 = North
 *             (``polygonbc::EdgeSide``).
 * \param t0,t1 Tangential interval on that edge, physical coordinates
 *              (y for West/East, x for South/North).
 * \param kind ``BCKind`` as int.
 * \param value Ghost depth for ``BCKind::FixedH``; ignored otherwise.
 */
struct BCSegment
{
    int side{0};
    amrex::Real t0{amrex::Real(0.0)};
    amrex::Real t1{amrex::Real(0.0)};
    int kind{0};
    amrex::Real value{amrex::Real(0.0)};
};

/**
 * \brief Flat segment list with per-side index ranges.
 *
 * ``segs[beg[side], end[side])`` holds the segments of one edge, sorted by
 * side.  Fixed capacity keeps the type POD and device-trivially-copyable;
 * the inputs parser caps the polygon count and ``buildSegmentMap`` fails
 * loudly if the cap is hit.
 */
struct SegmentMap
{
    static constexpr int kMaxSides    = 4;
    static constexpr int kMaxSegments = 1024;

    int beg[kMaxSides] = {0, 0, 0, 0}; ///< First segment index per side.
    int end[kMaxSides] = {0, 0, 0, 0}; ///< One past the last segment index.
    int nseg{0};                       ///< Total segments stored.
    BCSegment segs[kMaxSegments];      ///< Side-major segment array.

    void clear() noexcept { *this = SegmentMap{}; }
};

/**
 * \brief One parsed polygon plus its BC kind.
 *
 * Built from ``HydroEXA.bc_polygon_<n>`` / ``bc_type_<n>`` /
 * ``bc_value_<n>`` by the inputs parser (the vertex file is read here, at
 * map-build time, so a bad path aborts at startup).
 */
struct PolygonBCSpec
{
    polygonbc::Polygon poly;
    int kind{0};
    amrex::Real value{amrex::Real(0.0)};
};

/**
 * \brief Read a vertex file: first token = vertex count, then "x y" pairs.
 *
 * ``#`` comments and blank lines are allowed -- the same format the
 * PyHydroEXA raster tool (P1) accepts, so one polygon file serves both.
 * \throws std::runtime_error on a missing file or a malformed body.
 */
inline polygonbc::Polygon readPolygonFile (const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open polygon file: " + path);
    }

    amrex::Vector<amrex::Real> vals;
    std::string line;
    while (std::getline(in, line)) {
        const auto hash = line.find('#');
        if (hash != std::string::npos) { line.resize(hash); }
        std::istringstream ss(line);
        amrex::Real v;
        while (ss >> v) { vals.push_back(v); }
    }

    if (vals.empty()) {
        throw std::runtime_error("empty polygon file: " + path);
    }
    const int n = static_cast<int>(vals[0]);
    if (n < 3 || vals.size() < static_cast<amrex::Long>(1 + 2 * n)) {
        throw std::runtime_error("bad vertex count in polygon file: " + path);
    }

    polygonbc::Polygon poly;
    poly.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        poly.push_back({ vals[1 + 2 * i], vals[2 + 2 * i] });
    }
    return poly;
}

/**
 * \brief Build the segment map from polygons and domain bounds.
 *
 * Each polygon contributes one segment per domain edge it clips, all of the
 * polygon's kind/value.  Intervals come from ``polygonbc::edgeIntervals``
 * (sampled + bisected), so a polygon that ends exactly on an edge line still
 * registers.  \return false if the segment cap is exceeded (caller aborts).
 */
inline bool buildSegmentMap (SegmentMap& map,
                             const amrex::Vector<PolygonBCSpec>& specs,
                             amrex::Real xlo, amrex::Real xhi,
                             amrex::Real ylo, amrex::Real yhi)
{
    map.clear();

    amrex::Vector<BCSegment> all;
    for (const auto& spec : specs) {
        for (int side = 0; side < SegmentMap::kMaxSides; ++side) {
            amrex::Real fixed, lo, hi;
            switch (side) {
            case 0: fixed = xlo; lo = ylo; hi = yhi; break; // West
            case 1: fixed = xhi; lo = ylo; hi = yhi; break; // East
            case 2: fixed = ylo; lo = xlo; hi = xhi; break; // South
            default: fixed = yhi; lo = xlo; hi = xhi; break; // North
            }

            auto intervals = polygonbc::edgeIntervals(
                spec.poly, static_cast<polygonbc::EdgeSide>(side), fixed, lo, hi);

            for (const auto& [t0, t1] : intervals) {
                if (static_cast<int>(all.size()) >= SegmentMap::kMaxSegments) {
                    return false;
                }
                all.push_back(BCSegment{side, t0, t1, spec.kind, spec.value});
            }
        }
    }

    std::sort(all.begin(), all.end(),
              [](const BCSegment& a, const BCSegment& b) { return a.side < b.side; });

    map.nseg = static_cast<int>(all.size());
    for (int s = 0; s < map.nseg; ++s) { map.segs[s] = all[s]; }

    // one pass over the side-sorted list; -1 marks an empty side
    for (int side = 0; side < SegmentMap::kMaxSides; ++side) {
        map.beg[side] = map.end[side] = -1;
    }
    for (int s = 0; s < map.nseg; ) {
        int const side = map.segs[s].side;
        if (map.beg[side] < 0) { map.beg[side] = s; }
        int e = s;
        while (e < map.nseg && map.segs[e].side == side) { ++e; }
        map.end[side] = e;
        s = e;
    }
    for (int side = 0; side < SegmentMap::kMaxSides; ++side) {
        if (map.beg[side] < 0) { map.beg[side] = map.end[side] = 0; }
    }
    return true;
}

/**
 * \brief Host-side lookup: the segment covering tangential coordinate \p t
 *        on edge \p side, or nullptr.
 *
 * Linear scan over one side's range; segment counts are small by
 * construction (one per clipped run of an input polygon).  The device twin
 * lives in ``BCFill.H``'s fill kernel, which folds the scan into the ghost
 * loop.
 */
inline const BCSegment* lookupSegment (const SegmentMap& map, int side, amrex::Real t)
{
    if (side < 0 || side >= SegmentMap::kMaxSides) { return nullptr; }
    for (int s = map.beg[side]; s < map.end[side]; ++s) {
        const BCSegment& seg = map.segs[s];
        if (t >= seg.t0 && t <= seg.t1) { return &seg; }
    }
    return nullptr;
}

} // namespace hydro_bc

#endif // SEGMENTBC_H