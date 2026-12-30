// Unit tests for include/boundaries/PolygonBC.H (plans/polygon-boundaries.md P0).
// Host-only geometry: compile with plain g++ against a minimal AMReX
// config (see run_test.sh).

#include "../../include/boundaries/PolygonBC.H"

#include <cstdio>
#include <cstdlib>

using polygonbc::coverageFraction;
using polygonbc::edgeIntervals;
using polygonbc::pointInPolygon;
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

/// Safe interval accessor: out-of-range reads as NaN so a wrong size() fails
/// the CHECK instead of crashing the test binary.
static std::pair<amrex::Real,amrex::Real> at
(const amrex::Vector<std::pair<amrex::Real,amrex::Real>>& v, int i)
{
    return (i >= 0 && i < static_cast<int>(v.size()))
        ? v[i] : std::pair<amrex::Real,amrex::Real>{
                     static_cast<amrex::Real>(NAN), static_cast<amrex::Real>(NAN) };
}

int main ()
{
    // --- pointInPolygon: convex unit-ish square [0,2]x[0,1] -----------------
    {
        Polygon p = rect(0.0, 2.0, 0.0, 1.0);
        CHECK(pointInPolygon(p, 1.0, 0.5));
        CHECK(pointInPolygon(p, 0.1, 0.1));
        CHECK(!pointInPolygon(p, 3.0, 0.5));
        CHECK(!pointInPolygon(p, 1.0, 2.0));
        CHECK(!pointInPolygon(p, -1.0, 0.5));
    }

    // --- pointInPolygon: non-convex L-shape (even-odd must see the notch) ---
    {
        Polygon p{ { 0,0 }, { 2,0 }, { 2,1 }, { 1,1 }, { 1,2 }, { 0,2 } };
        CHECK(pointInPolygon(p, 1.5, 0.5));   // leg of the L
        CHECK(pointInPolygon(p, 0.5, 1.5));   // upright of the L
        CHECK(!pointInPolygon(p, 1.5, 1.5));  // the notch
    }

    // --- pointInPolygon: degenerate input ------------------------------------
    {
        CHECK(!pointInPolygon(Polygon{}, 0.0, 0.0));
        CHECK(!pointInPolygon(Polygon{ { 0,0 }, { 1,1 } }, 0.5, 0.5));
    }

    // --- edgeIntervals: polygon clips part of the west edge ------------------
    {
        Polygon p = rect(-1.0, 6.0, 0.25, 0.75);
        auto west = edgeIntervals(p, polygonbc::EdgeSide::West, 0.0, 0.0, 1.0);
        CHECK(west.size() == 1);
        CHECK(close(at(west, 0).first, 0.25) && close(at(west, 0).second, 0.75));

        auto east = edgeIntervals(p, polygonbc::EdgeSide::East, 10.0, 0.0, 1.0);
        CHECK(east.empty());                       // polygon stops at x = 6

        auto south = edgeIntervals(p, polygonbc::EdgeSide::South, 0.0, 0.0, 10.0);
        CHECK(south.empty());                      // polygon never reaches y = 0

        auto north = edgeIntervals(p, polygonbc::EdgeSide::North, 1.0, 0.0, 10.0);
        CHECK(north.empty());                      // polygon tops out at y = 0.75
    }

    // --- edgeIntervals: polygon clips part of the south edge ------------------
    {
        Polygon p = rect(2.0, 6.0, -0.5, 0.5);
        auto south = edgeIntervals(p, polygonbc::EdgeSide::South, 0.0, 0.0, 10.0);
        CHECK(south.size() == 1);
        CHECK(close(at(south, 0).first, 2.0) && close(at(south, 0).second, 6.0));

        auto west = edgeIntervals(p, polygonbc::EdgeSide::West, 0.0, 0.0, 1.0);
        CHECK(west.empty());                       // polygon starts at x = 2

        auto north = edgeIntervals(p, polygonbc::EdgeSide::North, 1.0, 0.0, 10.0);
        CHECK(north.empty());                      // polygon tops out at y = 0.5
    }

    // --- edgeIntervals: full-edge coverage -----------------------------------
    {
        Polygon p = rect(-1.0, 11.0, -1.0, 2.0);
        auto west  = edgeIntervals(p, polygonbc::EdgeSide::West,  0.0, 0.0,  1.0);
        auto south = edgeIntervals(p, polygonbc::EdgeSide::South, 0.0, 0.0, 10.0);
        CHECK(west.size() == 1);
        CHECK(close(at(west, 0).first, 0.0) && close(at(west, 0).second, 1.0));
        CHECK(south.size() == 1);
        CHECK(close(at(south, 0).first, 0.0) && close(at(south, 0).second, 10.0));
        CHECK(edgeIntervals(p, polygonbc::EdgeSide::North, 1.0, 0.0, 10.0).size() == 1);
        CHECK(edgeIntervals(p, polygonbc::EdgeSide::East, 10.0, 0.0, 1.0).size() == 1);
    }

    // --- edgeIntervals: two disjoint intervals on the west edge --------------
    {
        Polygon a = rect(-1.0, 0.5, 0.1, 0.3);
        Polygon b = rect(-1.0, 0.5, 0.6, 0.8);
        // test them as one polygon with a zero-area bridge would be fragile;
        // instead check each separately and the union via two calls
        auto ia = edgeIntervals(a, polygonbc::EdgeSide::West, 0.0, 0.0, 1.0);
        auto ib = edgeIntervals(b, polygonbc::EdgeSide::West, 0.0, 0.0, 1.0);
        CHECK(ia.size() == 1 && close(at(ia, 0).first, 0.1) && close(at(ia, 0).second, 0.3));
        CHECK(ib.size() == 1 && close(at(ib, 0).first, 0.6) && close(at(ib, 0).second, 0.8));
    }

    // --- edgeIntervals: exact rational intersection via bisection ------------
    {
        // hypotenuse (2/3,-1)-(0,1) crosses y = 0 at x = 1/3
        Polygon p{ { 0,-1 }, { 2.0/3.0,-1 }, { 0,1 } };
        auto south = edgeIntervals(p, polygonbc::EdgeSide::South, 0.0, 0.0, 10.0);
        CHECK(south.size() == 1);
        CHECK(close(at(south, 0).first, 0.0));
        CHECK(close(at(south, 0).second, 1.0/3.0, 1e-8));
    }

    // --- coverageFraction -----------------------------------------------------
    {
        Polygon p = rect(-1.0, 2.0, -1.0, 2.0);
        CHECK(close(coverageFraction(p, 0.0, 0.0, 1.0, 1.0), 1.0));
        CHECK(close(coverageFraction(rect(5.0, 6.0, 5.0, 6.0), 0.0, 0.0, 1.0, 1.0), 0.0));
        // half-plane x < 1/2 over the unit cell: exactly half the samples
        Polygon half{ { -1,-1 }, { 0.5,-1 }, { 0.5,2 }, { -1,2 } };
        CHECK(close(coverageFraction(half, 0.0, 0.0, 1.0, 1.0), 0.5));
    }

    if (failures == 0) {
        std::printf("PASS: all PolygonBC.H geometry tests\n");
        return 0;
    }
    std::printf("FAILURES: %d\n", failures);
    return 1;
}