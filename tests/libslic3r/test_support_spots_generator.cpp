#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "libslic3r/ExPolygon.hpp"
#include "libslic3r/Polygon.hpp"
#include "libslic3r/Support/SupportSpotsGenerator.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include "libslic3r/TriangleSelectorWrapper.hpp"

using namespace Slic3r;
using namespace Slic3r::SupportSpotsGenerator;

TEST_CASE("SupportSpotsGenerator Integrals and second moment on rectangle", "[SupportSpotsGenerator]")
{
    // 10mm (X) x 4mm (Y) rectangle centered at (5, 2)
    Polygon rect({
        Point::new_scale(0.0, 0.0),
        Point::new_scale(10.0, 0.0),
        Point::new_scale(10.0, 4.0),
        Point::new_scale(0.0, 4.0),
    });

    Integrals integrals(rect);
    CHECK_THAT(integrals.area, Catch::Matchers::WithinAbs(40.0, 1e-2));

    const Vec2f centroid = integrals.x_i / integrals.area;
    CHECK_THAT(centroid.x(), Catch::Matchers::WithinAbs(5.0, 1e-2));
    CHECK_THAT(centroid.y(), Catch::Matchers::WithinAbs(2.0, 1e-2));

    // Second moment about X axis through centroid: b * h^3 / 12 = 10 * 4^3 / 12 = 53.3333
    const float i_x = compute_second_moment(integrals, Vec2f(1.0f, 0.0f));
    CHECK_THAT(i_x, Catch::Matchers::WithinAbs(10.0 * 64.0 / 12.0, 0.1));

    // Second moment about Y axis through centroid: h * b^3 / 12 = 4 * 10^3 / 12 = 333.3333
    const float i_y = compute_second_moment(integrals, Vec2f(0.0f, 1.0f));
    CHECK_THAT(i_y, Catch::Matchers::WithinAbs(4.0 * 1000.0 / 12.0, 0.5));
}

TEST_CASE("SupportSpotsGenerator get_brim generates outer brim polygons", "[SupportSpotsGenerator]")
{
    ExPolygon sq(Polygon({
        Point::new_scale(0.0, 0.0),
        Point::new_scale(10.0, 0.0),
        Point::new_scale(10.0, 10.0),
        Point::new_scale(0.0, 10.0),
    }));

    Polygons no_brim = get_brim(sq, BrimType::btNoBrim, 5.0f);
    CHECK(no_brim.empty());

    Polygons outer_brim = get_brim(sq, BrimType::btOuterOnly, 5.0f);
    CHECK(!outer_brim.empty());
}

TEST_CASE("SupportSpotsGenerator gather_issues flags floating partial objects", "[SupportSpotsGenerator]")
{
    SupportPoints  points;
    PartialObjects partial_objects{
        PartialObject(Vec3f(0.0f, 0.0f, 5.0f), 100.0f, true),
        PartialObject(Vec3f(20.0f, 0.0f, 10.0f), 20.0f, false),
    };

    auto issues = gather_issues(points, partial_objects);
    REQUIRE(!issues.empty());
    CHECK(issues.front().first == SupportPointCause::UnstableFloatingPart);
    CHECK(issues.front().second == true);
}

TEST_CASE("TriangleSelectorWrapper enforce_spot paints bottom face enforcers", "[SupportSpotsGenerator]")
{
    TriangleMesh mesh = make_cube(20.0, 20.0, 20.0);
    // Elevate mesh by 10mm so bottom face sits at Z = 10mm above bed.
    Transform3d transform = Transform3d::Identity();
    transform.translate(Vec3d(0.0, 0.0, 10.0));
    Transform3d inv_transform = transform.inverse();

    TriangleSelectorWrapper wrapper(mesh, transform);
    const Vec3f             world_point(10.0f, 10.0f, 10.0f);
    const Vec3f             world_origin(10.0f, 10.0f, 0.0f);
    const Vec3f             local_point  = Vec3f(inv_transform.cast<float>() * world_point);
    const Vec3f             local_origin = Vec3f(inv_transform.cast<float>() * world_origin);

    wrapper.enforce_spot(local_point, local_origin, 2.0f);
    CHECK(wrapper.selector.has_facets(EnforcerBlockerType::ENFORCER));
}
