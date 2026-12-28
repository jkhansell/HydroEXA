// Unit tests for include/boundaries/SegmentBC.H (plans/polygon-boundaries.md P2).
// Host-only: compile with plain g++ against a minimal AMReX config
// (see run_test.sh).

#include "../../include/boundaries/SegmentBC.H"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

using hydro_bc::BCKind;
using hydro_bc::BCSegment;
using hydro_bc::buildSegmentMap;
using hydro_bc::lookupSegment;
using hydro_bc::PolygonBCSpec;
using hydro_bc::readPolygonFile;
using hydro_bc::SegmentMap;
using polygonbc::Polygon;
using polygonbc::Vertex;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

static Polygon rect (amrex::Real x0, amrex::Real x1, amrex::Real y0, amrex::Real y1)
{
    return Polygon{ { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } };
}

static bool close (amrex::Real a, amrex::Real b,
                   amrex::Real tol = amrex::Real(1e-9))
{
    return std::fabs(a - b) <= tol * (1.0 + std::fabs(a) + std::fabs(b));
}

// Domain used throughout: [0, 10] x [0, 5]
static amrex::Real const xlo = 0.0, xhi = 10.0, ylo = 0.0, yhi = 5.0;

int main ()
{
    // --- readPolygonFile: valid file with comments --------------------------
    {
        auto const path = std::filesystem::temp_directory_path() / "segbc_ok.txt";
        {
            std::ofstream f(path);
            f << "# wall segment\n4\n0 0\n2 0\n2 1\n0 1\n";
        }
        auto poly = readPolygonFile(path.string());
        CHECK(poly.size() == 4);
        CHECK(close(poly[2].x, 2.0) && close(poly[2].y, 1.0));
        std::filesystem::remove(path);
    }

    // --- readPolygonFile: malformed + missing -------------------------------
    {
        auto const path = std::filesystem::temp_directory_path() / "segbc_bad.txt";
        {
            std::ofstream f(path);
            f << "3\n0 0\n1 1\n"; // claims 3 vertices, gives 2
        }
        bool threw = false;
        try { readPolygonFile(path.string()); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        std::filesystem::remove(path);

        threw = false;
        try { readPolygonFile("/nonexistent/polygon/file.txt"); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }

    // --- empty spec list -> empty map ----------------------------------------
    {
        SegmentMap map;
        CHECK(buildSegmentMap(map, {}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 0);
        for (int s = 0; s < SegmentMap::kMaxSides; ++s) {
            CHECK(map.beg[s] == 0 && map.end[s] == 0);
        }
        CHECK(lookupSegment(map, 0, 2.5) == nullptr);
    }

    // --- one polygon clipping the west edge ----------------------------------
    {
        // polygon straddles x = 0 (west edge) over y in [1, 3.5]
        PolygonBCSpec spec;
        spec.poly = rect(-1.0, 4.0, 1.0, 3.5);
        spec.kind = static_cast<int>(BCKind::FixedH);
        spec.value = 0.25;

        SegmentMap map;
        CHECK(buildSegmentMap(map, {spec}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 1);
        CHECK(map.beg[0] == 0 && map.end[0] == 1);   // west range
        CHECK(map.beg[1] == 0 && map.end[1] == 0);   // east empty
        CHECK(map.beg[2] == 0 && map.end[2] == 0);   // south empty
        CHECK(map.beg[3] == 0 && map.end[3] == 0);   // north empty

        const BCSegment* seg = lookupSegment(map, 0, 2.0);
        CHECK(seg != nullptr);
        if (seg) {
            CHECK(seg->side == 0);
            CHECK(close(seg->t0, 1.0) && close(seg->t1, 3.5));
            CHECK(seg->kind == static_cast<int>(BCKind::FixedH));
            CHECK(close(seg->value, 0.25));
        }
        CHECK(lookupSegment(map, 0, 0.5) == nullptr);  // below the clip
        CHECK(lookupSegment(map, 0, 4.0) == nullptr);  // above the clip
        CHECK(lookupSegment(map, 1, 2.0) == nullptr);  // east untouched
        CHECK(lookupSegment(map, 2, 5.0) == nullptr);  // south untouched
    }

    // --- polygon covering all four edges -------------------------------------
    {
        PolygonBCSpec spec;
        spec.poly = rect(-1.0, 11.0, -1.0, 6.0);
        spec.kind = static_cast<int>(BCKind::Reflective);

        SegmentMap map;
        CHECK(buildSegmentMap(map, {spec}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 4);

        // every side has exactly one full-edge segment
        for (int side = 0; side < 4; ++side) {
            CHECK(map.end[side] - map.beg[side] == 1);
            const BCSegment* seg = lookupSegment(map, side, side < 2 ? 2.5 : 5.0);
            CHECK(seg != nullptr);
            if (seg) {
                CHECK(seg->side == side);
                CHECK(seg->kind == static_cast<int>(BCKind::Reflective));
            }
        }
        // endpoints of the west clip are covered (inclusive lookup)
        CHECK(lookupSegment(map, 0, 0.0) != nullptr);
        CHECK(lookupSegment(map, 0, 5.0) != nullptr);
        CHECK(lookupSegment(map, 0, -0.1) == nullptr);
    }

    // --- two polygons, different kinds, same edge ----------------------------
    {
        PolygonBCSpec a;
        a.poly = rect(-1.0, 2.0, 0.5, 1.5);   // west edge, y in [0.5, 1.5]
        a.kind = static_cast<int>(BCKind::Reflective);

        PolygonBCSpec b;
        b.poly = rect(-1.0, 2.0, 3.0, 4.0);   // west edge, y in [3, 4]
        b.kind = static_cast<int>(BCKind::FixedH);
        b.value = 1.75;

        SegmentMap map;
        CHECK(buildSegmentMap(map, {a, b}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 2);
        CHECK(map.beg[0] == 0 && map.end[0] == 2);

        const BCSegment* s1 = lookupSegment(map, 0, 1.0);
        const BCSegment* s2 = lookupSegment(map, 0, 3.5);
        CHECK(s1 != nullptr && s2 != nullptr);
        if (s1 && s2) {
            CHECK(s1 != s2);
            CHECK(s1->kind == static_cast<int>(BCKind::Reflective));
            CHECK(s2->kind == static_cast<int>(BCKind::FixedH));
            CHECK(close(s2->value, 1.75));
        }
        CHECK(lookupSegment(map, 0, 2.5) == nullptr); // between the clips
    }

    // --- polygon entirely outside the domain contributes nothing -------------
    {
        PolygonBCSpec spec;
        spec.poly = rect(20.0, 30.0, 20.0, 30.0);
        SegmentMap map;
        CHECK(buildSegmentMap(map, {spec}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 0);
    }

    // --- ranges stay consistent for a multi-edge polygon ---------------------
    {
        // L-shape straddling west and south edges
        PolygonBCSpec spec;
        spec.poly = Polygon{ { -1.0, -1.0 }, { 3.0, -1.0 }, { 3.0, 1.0 },
                             { 1.0, 1.0 }, { 1.0, 4.0 }, { -1.0, 4.0 } };
        SegmentMap map;
        CHECK(buildSegmentMap(map, {spec}, xlo, xhi, ylo, yhi));
        CHECK(map.nseg == 2); // west clip + south clip
        for (int side = 0; side < 4; ++side) {
            CHECK(map.beg[side] >= 0 && map.end[side] >= map.beg[side]);
            CHECK(map.end[side] <= map.nseg);
            // every segment in the range really belongs to this side
            for (int s = map.beg[side]; s < map.end[side]; ++s) {
                CHECK(map.segs[s].side == side);
            }
        }
        CHECK(lookupSegment(map, 0, 2.0) != nullptr); // west, y in [0, 4]
        CHECK(lookupSegment(map, 2, 2.0) != nullptr); // south, x in [0, 3]
        CHECK(lookupSegment(map, 2, 5.0) == nullptr); // south ends at x = 3
    }

    if (failures == 0) {
        std::printf("PASS: all SegmentBC.H map tests\n");
        return 0;
    }
    std::printf("FAILURES: %d\n", failures);
    return 1;
}