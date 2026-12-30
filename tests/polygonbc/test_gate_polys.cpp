// Validates the P2 gate polygon files (tests/dambreak_dry/polygonbc/) against
// the dambreak_dry domain [0, 10] x [0, 1.25] from inputs_amr:
//   poly_x.txt must clip exactly the west/east edges (kind 1 = transmissive),
//   poly_y.txt must clip exactly the south/north edges (kind 0 = reflective),
//   together they cover every edge fully -- the inputs_amr_segfull contract
//   that makes the segfull run byte-identical to the uniform-BC run.
// Compile with plain g++ via run_test.sh; run from tests/polygonbc/.

#include "../../include/boundaries/SegmentBC.H"

#include <cmath>
#include <cstdio>
#include <string>

using hydro_bc::buildSegmentMap;
using hydro_bc::lookupSegment;
using hydro_bc::PolygonBCSpec;
using hydro_bc::readPolygonFile;
using hydro_bc::SegmentMap;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

// inputs_amr domain: 10 x 1.25
static amrex::Real const xlo = 0.0, xhi = 10.0, ylo = 0.0, yhi = 1.25;

int main (int argc, char** argv)
{
    // Polygons are passed as argv[1] (polygon directory); test can run from anywhere
    std::string poly_dir = (argc > 1) ? argv[1] : "../dambreak_dry/polygonbc";
    std::string poly_x_path = poly_dir + "/poly_x.txt";
    std::string poly_y_path = poly_dir + "/poly_y.txt";
    
    // --- poly_x: west + east only, kind 1 ----------------------------------
    {
        PolygonBCSpec sx;
        sx.poly = readPolygonFile(poly_x_path);
        sx.kind = 1; // transmissive = uniform x BC
        CHECK(sx.poly.size() == 4);

        SegmentMap mx;
        CHECK(buildSegmentMap(mx, {sx}, xlo, xhi, ylo, yhi));
        CHECK(mx.nseg == 2);

        CHECK(mx.end[0] - mx.beg[0] == 1); // west
        CHECK(mx.end[1] - mx.beg[1] == 1); // east
        CHECK(mx.end[2] - mx.beg[2] == 0); // south untouched
        CHECK(mx.end[3] - mx.beg[3] == 0); // north untouched

        // full-edge coverage: interval must contain every cell-centre row,
        // i.e. start within 1e-3 of the edge and end within 1e-3 of the far
        // side (coarsest level-0 half-cell is ~0.039, far above 1e-3)
        auto const* w = lookupSegment(mx, 0, 0.6);
        auto const* e = lookupSegment(mx, 1, 0.6);
        CHECK(w != nullptr && w->kind == 1);
        CHECK(e != nullptr && e->kind == 1);
        if (w) { CHECK(w->t0 < 1e-3 && w->t1 > yhi - 1e-3); }
        if (e) { CHECK(e->t0 < 1e-3 && e->t1 > yhi - 1e-3); }

        // mid-tangential probes on the covered edges hit; the untouched
        // edges never do
        CHECK(lookupSegment(mx, 0, 0.039) != nullptr);
        CHECK(lookupSegment(mx, 0, yhi - 0.039) != nullptr);
        CHECK(lookupSegment(mx, 2, 5.0) == nullptr);
        CHECK(lookupSegment(mx, 3, 5.0) == nullptr);
    }

    // --- poly_y: south + north only, kind 0 ---------------------------------
    {
        PolygonBCSpec sy;
        sy.poly = readPolygonFile(poly_y_path);
        sy.kind = 0; // reflective = uniform y BC
        CHECK(sy.poly.size() == 4);

        SegmentMap my;
        CHECK(buildSegmentMap(my, {sy}, xlo, xhi, ylo, yhi));
        CHECK(my.nseg == 2);

        CHECK(my.end[0] - my.beg[0] == 0); // west untouched
        CHECK(my.end[1] - my.beg[1] == 0); // east untouched
        CHECK(my.end[2] - my.beg[2] == 1); // south
        CHECK(my.end[3] - my.beg[3] == 1); // north

        auto const* s = lookupSegment(my, 2, 5.0);
        auto const* n = lookupSegment(my, 3, 5.0);
        CHECK(s != nullptr && s->kind == 0);
        CHECK(n != nullptr && n->kind == 0);
        if (s) { CHECK(s->t0 < 1e-3 && s->t1 > xhi - 1e-3); }
        if (n) { CHECK(n->t0 < 1e-3 && n->t1 > xhi - 1e-3); }

        CHECK(lookupSegment(my, 0, 0.6) == nullptr);
        CHECK(lookupSegment(my, 1, 0.6) == nullptr);
    }

    // --- combined (inputs_amr_segfull): every edge, one kind each -----------
    {
        PolygonBCSpec sx;
        sx.poly = readPolygonFile(poly_x_path);
        sx.kind = 1;
        PolygonBCSpec sy;
        sy.poly = readPolygonFile(poly_y_path);
        sy.kind = 0;

        SegmentMap m;
        CHECK(buildSegmentMap(m, {sx, sy}, xlo, xhi, ylo, yhi));
        CHECK(m.nseg == 4);

        auto const* w = lookupSegment(m, 0, 0.6);
        auto const* e = lookupSegment(m, 1, 0.6);
        auto const* s = lookupSegment(m, 2, 5.0);
        auto const* n = lookupSegment(m, 3, 5.0);
        CHECK(w && w->kind == 1);
        CHECK(e && e->kind == 1);
        CHECK(s && s->kind == 0);
        CHECK(n && n->kind == 0);

        // no double coverage: each side has exactly one segment
        for (int side = 0; side < 4; ++side) {
            CHECK(m.end[side] - m.beg[side] == 1);
        }
    }

    if (failures == 0) {
        std::printf("PASS: gate polygon files match the segfull contract\n");
        return 0;
    }
    std::printf("FAILURES: %d\n", failures);
    return 1;
}