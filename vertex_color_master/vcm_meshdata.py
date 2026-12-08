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


# ---------------------------------------------------------------------
# Ambient occlusion (pure numpy + a ray test callback)
# ---------------------------------------------------------------------

def hemisphere_directions(samples, seed=1):
    """
    Cosine weighted directions on the +Z hemisphere (Fibonacci spiral with a
    seeded rotation), shape (samples, 3).
    """
    rng = np.random.default_rng(seed)
    i = np.arange(samples) + 0.5
    r = np.sqrt(i / samples)                       # cosine weighting
    phi = i * np.pi * (3.0 - np.sqrt(5.0)) + rng.uniform(0.0, 2.0 * np.pi)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = np.sqrt(np.maximum(0.0, 1.0 - r * r))
    return np.stack([x, y, z], axis=1)


def tangent_frames(normals):
    """Orthonormal (t, b, n) per normal."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(helper, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    return t, b, n


def vertex_ambient_occlusion(co, normals, ray_hit, samples=32, distance=1.0,
                             two_sided=True, seed=1, bias=1e-4, vert_mask=None):
    """
    AO per vertex: 1 = open, 0 = fully occluded.
    ray_hit(origin(3,), direction(3,), max_distance) -> bool
    two_sided: average the hemispheres on both sides (thin foliage cards).
    """
    n_verts = len(co)
    ao = np.ones(n_verts)
    if n_verts == 0 or samples <= 0 or distance <= 0.0:
        return ao
    local = hemisphere_directions(samples, seed)
    t, b, n = tangent_frames(np.asarray(normals, dtype=np.float64))
    sides = (1.0, -1.0) if two_sided else (1.0,)
    idx = range(n_verts) if vert_mask is None else np.nonzero(vert_mask)[0].tolist()
    for v in idx:
        open_rays = 0
        total = 0
        for side in sides:
            nn = n[v] * side
            tt = t[v] * side
            dirs = local[:, 0:1] * tt + local[:, 1:2] * b[v] + local[:, 2:3] * nn
            origin = co[v] + nn * bias
            for d in dirs:
                total += 1
                if not ray_hit(origin, d, distance):
                    open_rays += 1
        ao[v] = open_rays / total
    return ao


# ---------------------------------------------------------------------
# Distance from selected vertices
# ---------------------------------------------------------------------

def geodesic_distance(co, edges, sources):
    """Shortest path length along edges from any source vertex (inf if unreachable)."""
    import heapq
    n = len(co)
    dist = np.full(n, np.inf)
    if len(sources) == 0:
        return dist
    a = edges[:, 0]
    b = edges[:, 1]
    w = np.linalg.norm(co[a] - co[b], axis=1)
    adj = [[] for _ in range(n)]
    for i, j, l in zip(a.tolist(), b.tolist(), w.tolist()):
        adj[i].append((j, l))
        adj[j].append((i, l))
    heap = []
    for s in np.asarray(sources).tolist():
        dist[s] = 0.0
        heap.append((0.0, s))
    heapq.heapify(heap)
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for u, l in adj[v]:
            nd = d + l
            if nd < dist[u]:
                dist[u] = nd
                heapq.heappush(heap, (nd, u))
    return dist


def euclidean_distance(co, sources, chunk=4096):
    """Straight-line distance to the nearest source vertex."""
    n = len(co)
    out = np.full(n, np.inf)
    src = co[np.asarray(sources)]
    if len(src) == 0:
        return out
    for i in range(0, n, chunk):
        d = np.linalg.norm(co[i:i + chunk, None, :] - src[None, :, :], axis=2)
        out[i:i + chunk] = d.min(axis=1)
    return out


def selection_gradient_values(co, edges, sources, mode='GEODESIC', gamma=1.0, invert=False):
    """
    0 at the selected vertices -> 1 at the farthest vertex.
    GEODESIC follows the surface; parts not connected to the selection fall back
    to straight-line distance so they still get a value.
    """
    if mode == 'GEODESIC':
        d = geodesic_distance(co, edges, sources)
        far = ~np.isfinite(d)
        if np.any(far):
            d[far] = euclidean_distance(co, sources)[far]
    else:
        d = euclidean_distance(co, sources)
    finite = np.isfinite(d)
    dmax = d[finite].max() if np.any(finite) else 0.0
    t = np.where(finite, d / dmax, 1.0) if dmax > 1e-12 else np.zeros(len(co))
    t = np.clip(t, 0.0, 1.0) ** max(gamma, 1e-3)
    return 1.0 - t if invert else t


# ---------------------------------------------------------------------
# Bake to texture: rasterize UV triangles (pure numpy)
# ---------------------------------------------------------------------

def rasterize_uv_triangles(uvs, values, tri_loops, size, overlap='LAST'):
    """
    uvs       : (L, 2) UV per loop
    values    : (L, C) value per loop (e.g. RGBA)
    tri_loops : (T, 3) loop indices per triangle
    size      : (width, height)
    overlap   : 'LAST' | 'AVERAGE' | 'MAX' for overlapping UV shells
    Returns (image (H, W, C) float, filled (H, W) bool). Row 0 is the bottom (V = 0).
    """
    w, h = int(size[0]), int(size[1])
    c = values.shape[1]
    img = np.zeros((h, w, c), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.int32)
    filled = np.zeros((h, w), dtype=bool)
    px = uvs[:, 0] * w - 0.5          # pixel centres at (i + 0.5) / w
    py = uvs[:, 1] * h - 0.5
    eps = 1e-7

    for t in tri_loops:
        x = px[t]
        y = py[t]
        x0 = max(int(np.floor(x.min())), 0)
        x1 = min(int(np.ceil(x.max())), w - 1)
        y0 = max(int(np.floor(y.min())), 0)
        y1 = min(int(np.ceil(y.max())), h - 1)
        if x0 > x1 or y0 > y1:
            continue
        det = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(det) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / det
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / det
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps)
        if not np.any(inside):
            continue
        col = (l0[..., None] * values[t[0]] + l1[..., None] * values[t[1]] + l2[..., None] * values[t[2]])
        sub = img[y0:y1 + 1, x0:x1 + 1]
        if overlap == 'AVERAGE':
            sub[inside] += col[inside]
            cnt[y0:y1 + 1, x0:x1 + 1][inside] += 1
        elif overlap == 'MAX':
            fsub = filled[y0:y1 + 1, x0:x1 + 1]
            sub[inside] = np.where(fsub[inside][:, None], np.maximum(sub[inside], col[inside]), col[inside])
        else:
            sub[inside] = col[inside]
        filled[y0:y1 + 1, x0:x1 + 1] |= inside

    if overlap == 'AVERAGE':
        img[filled] /= cnt[filled][:, None]
    return np.clip(img, 0.0, 1.0), filled


def dilate(img, filled, iterations):
    """Grow filled pixels outward (padding), averaging filled 4-neighbours."""
    img = img.copy()
    filled = filled.copy()
    for _ in range(max(0, int(iterations))):
        acc = np.zeros_like(img)
        n = np.zeros(filled.shape, dtype=np.int32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            f = np.roll(filled, (dy, dx), axis=(0, 1))
            v = np.roll(img, (dy, dx), axis=(0, 1))
            # no wrap-around at the borders
            if dy == 1:
                f[0, :] = False
            elif dy == -1:
                f[-1, :] = False
            if dx == 1:
                f[:, 0] = False
            elif dx == -1:
                f[:, -1] = False
            acc[f] += v[f]
            n += f
        grow = (~filled) & (n > 0)
        if not np.any(grow):
            break
        img[grow] = acc[grow] / n[grow][:, None]
        filled |= grow
    return img, filled
