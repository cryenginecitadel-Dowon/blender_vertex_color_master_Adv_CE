#  ***** GPL LICENSE BLOCK *****
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <http://www.gnu.org/licenses/>.
#  All rights reserved.
#  ***** GPL LICENSE BLOCK *****

"""
Direct mesh-data helpers (numpy).

These replace code paths that used to switch object modes inside an operator
(Edit Mode for bmesh islands, Weight Paint for blur). Switching modes inside an
operator breaks the Redo panel, because Redo = undo + re-run of execute().
Everything here works on mesh arrays in place, in any mode except Edit Mode.

The pure functions (no bpy) can be tested outside Blender.
"""

import numpy as np


# ---------------------------------------------------------------------
# Pure numpy (testable without Blender)
# ---------------------------------------------------------------------

def loop_poly_index(poly_start, poly_total, n_loops):
    loop_poly = np.empty(n_loops, dtype=np.int64)
    for p, (s, t) in enumerate(zip(poly_start.tolist(), poly_total.tolist())):
        loop_poly[s:s + t] = p
    return loop_poly


def face_islands(loop_edge, loop_poly, n_polys, face_mask=None):
    """
    Group faces into islands connected through shared edges.
    face_mask: optional bool array; only masked faces take part and
               connectivity only passes through masked faces.
    Returns a list of face index arrays, ordered by their lowest face index
    (same order as the previous bmesh flood fill).
    """
    if face_mask is None:
        face_mask = np.ones(n_polys, dtype=bool)

    parent = np.arange(n_polys)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    use = face_mask[loop_poly]
    e = loop_edge[use]
    p = loop_poly[use]
    order = np.argsort(e, kind='stable')
    e = e[order]
    p = p[order]
    same = np.nonzero(e[1:] == e[:-1])[0]
    for i in same.tolist():
        a, b = find(int(p[i])), find(int(p[i + 1]))
        if a != b:
            if a < b:
                parent[b] = a
            else:
                parent[a] = b

    faces = np.nonzero(face_mask)[0]
    roots = np.array([find(int(f)) for f in faces], dtype=np.int64)
    islands = {}
    for f, r in zip(faces.tolist(), roots.tolist()):
        islands.setdefault(r, []).append(f)
    return [np.array(islands[r], dtype=np.int64) for r in sorted(islands, key=lambda r: islands[r][0])]


def smooth_vertex_values(values, edges, factor=0.5, iterations=1, expand=0.0, vert_mask=None):
    """
    Same smoothing as Blender's 'Smooth Vertex Weights' (vertex_group_smooth):
      new = (1 - factor) * w + factor * weighted_average(neighbours)
    expand > 0 favours higher neighbours (grow), expand < 0 favours lower (shrink).
    Only vertices in vert_mask are changed (neighbours are still read).
    """
    w = np.asarray(values, dtype=np.float64).copy()
    if len(edges) == 0 or factor <= 0.0:
        return w
    a = edges[:, 0]
    b = edges[:, 1]
    iexpand = 1.0 - abs(expand)
    sign = 1 if expand > 0.0 else (-1 if expand < 0.0 else 0)
    n = len(w)
    for _ in range(max(1, int(iterations))):
        prev = w
        # contributions of b to a, and of a to b
        fa = np.ones(len(a))
        fb = np.ones(len(a))
        if sign == 1:
            fa[prev[b] < prev[a]] = iexpand
            fb[prev[a] < prev[b]] = iexpand
        elif sign == -1:
            fa[prev[b] > prev[a]] = iexpand
            fb[prev[a] > prev[b]] = iexpand
        acc = np.zeros(n)
        tot = np.zeros(n)
        np.add.at(acc, a, prev[b] * fa)
        np.add.at(tot, a, fa)
        np.add.at(acc, b, prev[a] * fb)
        np.add.at(tot, b, fb)
        avg = np.where(tot > 0.0, acc / np.maximum(tot, 1e-12), prev)
        new = (1.0 - factor) * prev + factor * avg
        new = np.where(tot > 0.0, new, prev)
        if vert_mask is not None:
            new = np.where(vert_mask, new, prev)
        w = new
    return w


# ---------------------------------------------------------------------
# Blender mesh access
# ---------------------------------------------------------------------

def mesh_arrays(mesh):
    """Basic topology arrays."""
    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)
    loop_vert = np.empty(n_loops, dtype=np.int64)
    loop_edge = np.empty(n_loops, dtype=np.int64)
    mesh.loops.foreach_get('vertex_index', loop_vert)
    mesh.loops.foreach_get('edge_index', loop_edge)
    poly_start = np.empty(n_polys, dtype=np.int64)
    poly_total = np.empty(n_polys, dtype=np.int64)
    mesh.polygons.foreach_get('loop_start', poly_start)
    mesh.polygons.foreach_get('loop_total', poly_total)
    loop_poly = loop_poly_index(poly_start, poly_total, n_loops)
    return loop_vert, loop_edge, loop_poly, poly_start, poly_total


def edge_vertices(mesh):
    n = len(mesh.edges)
    ev = np.empty(n * 2, dtype=np.int64)
    mesh.edges.foreach_get('vertices', ev)
    return ev.reshape(n, 2)


def paint_face_mask(mesh):
    """Faces affected under the current paint mask (None = all faces)."""
    if mesh.use_paint_mask:
        sel = np.empty(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get('select', sel)
        return sel
    if mesh.use_paint_mask_vertex:
        # a face takes part when any of its vertices is selected
        vsel = np.empty(len(mesh.vertices), dtype=bool)
        mesh.vertices.foreach_get('select', vsel)
        loop_vert, _le, loop_poly, _ps, _pt = mesh_arrays(mesh)
        sel = np.zeros(len(mesh.polygons), dtype=bool)
        sel[loop_poly[vsel[loop_vert]]] = True
        return sel
    return None


def paint_vertex_mask(mesh):
    """Vertices affected under the current paint mask (None = all vertices)."""
    if mesh.use_paint_mask_vertex:
        vsel = np.empty(len(mesh.vertices), dtype=bool)
        mesh.vertices.foreach_get('select', vsel)
        return vsel
    if mesh.use_paint_mask:
        sel = np.empty(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get('select', sel)
        loop_vert, _le, loop_poly, _ps, _pt = mesh_arrays(mesh)
        vmask = np.zeros(len(mesh.vertices), dtype=bool)
        vmask[loop_vert[sel[loop_poly]]] = True
        return vmask
    return None


def read_corner_colors(attr, n_loops, prop='color_srgb'):
    """
    Read a Face Corner color attribute as an (n_loops, 4) array.
    'color_srgb' gives the stored byte values (what bmesh color layers used),
    falling back to 'color' on older builds.
    Returns (array, property_name_used).
    """
    buf = np.empty(n_loops * 4, dtype=np.float32)
    for name in (prop, 'color'):
        try:
            attr.data.foreach_get(name, buf)
            return buf.reshape(n_loops, 4), name
        except (AttributeError, TypeError, RuntimeError):
            continue
    raise RuntimeError("Cannot read color attribute '{0}'".format(attr.name))


def write_corner_colors(mesh, attr, colors, prop):
    attr.data.foreach_set(prop, np.ascontiguousarray(colors, dtype=np.float32).ravel())
    mesh.update()


def selected_face_mask(mesh):
    """
    Faces used by the island tools: selected faces when a paint mask is on
    (same rule as the previous bmesh code: face.select), otherwise None.
    """
    if mesh.use_paint_mask or mesh.use_paint_mask_vertex:
        sel = np.empty(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get('select', sel)
        return sel
    return None


def mesh_face_islands(mesh, face_mask=None):
    loop_vert, loop_edge, loop_poly, poly_start, poly_total = mesh_arrays(mesh)
    islands = face_islands(loop_edge, loop_poly, len(mesh.polygons), face_mask)
    return islands, poly_start, poly_total


def island_loop_indices(island_faces, poly_start, poly_total):
    if len(island_faces) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(poly_start[f], poly_start[f] + poly_total[f]) for f in island_faces.tolist()])
