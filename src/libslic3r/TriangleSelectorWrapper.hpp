///|/ Copyright (c) Prusa Research 2022 Pavel Mikuš @Godrak
///|/
///|/ PrusaSlicer is released under the terms of the AGPLv3 or higher
///|/
#ifndef SRC_LIBSLIC3R_TRIANGLESELECTORWRAPPER_HPP_
#define SRC_LIBSLIC3R_TRIANGLESELECTORWRAPPER_HPP_

#include "AABBTreeIndirect.hpp"
#include "Point.hpp"
#include "TriangleSelector.hpp"

namespace Slic3r {
class TriangleMesh;

class TriangleSelectorWrapper
{
public:
    const TriangleMesh               &mesh;
    const Transform3d                &mesh_transform;
    TriangleSelector                  selector;
    AABBTreeIndirect::Tree<3, float>  triangles_tree;

    TriangleSelectorWrapper(const TriangleMesh &mesh, const Transform3d &mesh_transform);

    void enforce_spot(const Vec3f &point, const Vec3f &origin, float radius);
};

} // namespace Slic3r

#endif /* SRC_LIBSLIC3R_TRIANGLESELECTORWRAPPER_HPP_ */
