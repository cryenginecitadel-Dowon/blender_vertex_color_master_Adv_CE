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
CryEngine Detail Bending - vertex color generator (pure numpy, no bpy).

Channel layout (CryEngine vegetation detail bending):
  R : leaf edge flutter    - 0 on the midrib, 1 on the leaf outline
  G : per-leaf phase       - one random value per leaf (mesh/UV island)
  B : leaf bending (Z)     - 0 at the leaf base / root, 1 at the leaf tip

All functions work on flat numpy arrays so they can be tested outside Blender.
"""

import random
import numpy as np


class BendParams:
    """Plain container for generator settings (mirrors operator properties)."""

    def __init__(self, **kw):
        # island detection
        self.island_mode = 'UV'          # 'UV' (UV shell + mesh connectivity) | 'MESH'
        self.axis_mode = 'AUTO'          # 'AUTO' | 'UV_V_UP' | 'UV_V_DOWN'
        self.root = np.zeros(3)          # plant root position (object local space)

        # red - edge flutter
        self.r_falloff = 1.5             # power curve midrib -> edge
        self.r_strength = 1.0
        self.r_base_fade = 0.1           # fade red to 0 near the leaf base (0..1 of leaf length)
        self.r_tip = 0.1                 # leaf tip counts as edge over this length (0..1)
        self.r_bins = 12                 # slices along the leaf used to measure local width
        self.r_mode = 'AUTO'             # 'AUTO' | 'BOUNDARY' (open mesh border = 1) | 'WIDTH' (slice width only)
        self.split_ratio = 1.6           # AUTO: border length / outline length above this = split leaf
        self.min_interior = 0.15         # AUTO: fewer interior vertices than this fraction = split leaf

        # green - phase
        self.g_min = 0.0
        self.g_max = 1.0
        self.seed = 1

        # blue - bending
        self.b_mode = 'LEAF'             # 'LEAF' | 'ROOT_DISTANCE' | 'HEIGHT' | 'LEAF_X_ROOT'
        self.b_start = 0.0               # gradient starts here (0..1 of length)
        self.b_gamma = 1.0
        self.b_min = 0.0
        self.b_max = 1.0

        for k, v in kw.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------

def _uv_close(a, b, eps):
    return abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps


def build_loop_poly(poly_start, poly_total, n_loops):
    loop_poly = np.empty(n_loops, dtype=np.int64)
    for p, (s, t) in enumerate(zip(poly_start.tolist(), poly_total.tolist())):
        loop_poly[s:s + t] = p
    return loop_poly


def build_face_islands(loop_vert, poly_start, poly_total, uvs=None, eps=1e-5):
    """
    Group polygons into islands.
    uvs is None  -> mesh connectivity only.
    uvs given    -> faces join only across edges whose UVs are continuous
                    (= UV shell AND mesh connectivity; overlapping UV shells used
                    by several leaves still give one island per 3D leaf).
    Returns (island_of_poly[int], island_count).
    """
    n = len(poly_start)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lv = loop_vert.tolist()
    uvl = uvs.tolist() if uvs is not None else None
    edge_map = {}
    for p, (s, t) in enumerate(zip(poly_start.tolist(), poly_total.tolist())):
        for i in range(t):
            la = s + i
            lb = s + (i + 1) % t
            va, vb = lv[la], lv[lb]
            if va < vb:
                edge_map.setdefault((va, vb), []).append((p, la, lb))
            else:
                edge_map.setdefault((vb, va), []).append((p, lb, la))

    for entries in edge_map.values():
        m = len(entries)
        if m < 2:
            continue
        for i in range(m):
            p0, a0, b0 = entries[i]
            for j in range(i + 1, m):
                p1, a1, b1 = entries[j]
                if uvl is not None and not (
                    _uv_close(uvl[a0], uvl[a1], eps) and _uv_close(uvl[b0], uvl[b1], eps)
                ):
                    continue
                r0, r1 = find(p0), find(p1)
                if r0 != r1:
                    parent[r1] = r0

    labels = {}
    island_of_poly = np.empty(n, dtype=np.int64)
    for p in range(n):
        island_of_poly[p] = labels.setdefault(find(p), len(labels))
    return island_of_poly, len(labels)


def build_boundary_segments(loop_vert, poly_start, poly_total):
    """
    Open mesh border edges (used by exactly one face, ignoring UV seams).
    Returns (N,2) array of loop index pairs (la, lb) on the owning face.
    """
    lv = loop_vert.tolist()
    edge_map = {}
    for p, (s, t) in enumerate(zip(poly_start.tolist(), poly_total.tolist())):
        for i in range(t):
            la = s + i
            lb = s + (i + 1) % t
            va, vb = lv[la], lv[lb]
            key = (va, vb) if va < vb else (vb, va)
            ent = edge_map.get(key)
            if ent is None:
                edge_map[key] = [la, lb, 1]
            else:
                ent[2] += 1
    segs = [(e[0], e[1]) for e in edge_map.values() if e[2] == 1]
    if not segs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(segs, dtype=np.int64)


def point_segment_distance(pts, a, b, chunk=2048):
    """Min distance from each point (N,2) to a set of segments a->b (S,2)."""
    n = len(pts)
    out = np.full(n, np.inf)
    if len(a) == 0 or n == 0:
        return out
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-24)
    for i in range(0, n, chunk):
        P = pts[i:i + chunk, None, :]                       # (n,1,2)
        t = np.clip(((P - a[None]) * ab[None]).sum(axis=2) / ab2[None], 0.0, 1.0)
        proj = a[None] + t[..., None] * ab[None]
        d = np.sqrt(((P - proj) ** 2).sum(axis=2))
        out[i:i + chunk] = d.min(axis=1)
    return out


def convex_hull_perimeter(pts):
    """Perimeter of the 2D convex hull (monotone chain)."""
    P = np.unique(np.round(pts, 9), axis=0)
    if len(P) < 3:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))].tolist()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1).sum())


def is_split_leaf(pts2, seg_a, seg_b, loop_verts, border_verts, split_ratio, min_interior):
    """
    Split (slit / pinnate) leaf detection:
      - open border much longer than the leaf outline (slits), or
      - almost no vertices inside the leaf (thin strips).
    """
    uniq = np.unique(loop_verts)
    if len(uniq) == 0:
        return False
    interior = 1.0 - float(np.isin(uniq, border_verts).sum()) / len(uniq)
    if interior < min_interior:
        return True
    hull = convex_hull_perimeter(pts2)
    if hull <= 1e-12:
        return False
    border_len = float(np.linalg.norm(seg_b - seg_a, axis=1).sum())
    return border_len / hull > split_ratio


# ---------------------------------------------------------------------
# Per-island leaf frame (axis along the leaf, axis across the leaf)
# ---------------------------------------------------------------------

def _pca_2d(pts):
    c = pts.mean(axis=0)
    x = pts - c
    cov = x.T @ x / max(len(pts), 1)
    w, v = np.linalg.eigh(cov)
    return c, v[:, -1], v[:, -2] if v.shape[1] > 1 else v[:, -1]


def _flatten_3d(pts3):
    """Project 3D points onto their two main PCA axes (fallback when no UVs)."""
    c = pts3.mean(axis=0)
    x = pts3 - c
    cov = x.T @ x / max(len(pts3), 1)
    w, v = np.linalg.eigh(cov)
    return np.stack([x @ v[:, -1], x @ v[:, -2]], axis=1)


def leaf_coordinates(pts2, pos3, root, axis_mode='AUTO'):
    """
    pts2 : (N,2) UV (or flattened) coordinates of the island's loops
    pos3 : (N,3) 3D positions of the same loops
    Returns (t, w): t = 0 at leaf base .. 1 at tip, w = signed offset across the leaf.
    """
    if axis_mode == 'UV_V_UP':
        s = pts2[:, 1].copy()
        w = pts2[:, 0] - pts2[:, 0].mean()
    elif axis_mode == 'UV_V_DOWN':
        s = -pts2[:, 1]
        w = pts2[:, 0] - pts2[:, 0].mean()
    else:
        c, major, minor = _pca_2d(pts2)
        x = pts2 - c
        s = x @ major
        w = x @ minor
        # orient: the end closer to the plant root is the leaf base
        d = np.linalg.norm(pos3 - root, axis=1)
        if np.sum((s - s.mean()) * (d - d.mean())) < 0.0:
            s = -s

    smin, smax = s.min(), s.max()
    span = smax - smin
    t = (s - smin) / span if span > 1e-12 else np.zeros_like(s)
    return t, w


def midrib_frame(t, w, bins=12):
    """Returns (distance to midrib, local half width) per point."""
    n = len(t)
    bins = max(1, int(bins))
    idx = np.minimum((t * bins).astype(np.int64), bins - 1)
    wmin = np.full(bins, np.nan)
    wmax = np.full(bins, np.nan)
    for b in range(bins):
        sel = idx == b
        if np.any(sel):
            wmin[b] = w[sel].min()
            wmax[b] = w[sel].max()
    centers = (np.arange(bins) + 0.5) / bins
    ok = ~np.isnan(wmin)
    if n == 0 or not np.any(ok):
        return np.zeros(n), np.ones(n)
    mid = np.interp(t, centers[ok], (wmin[ok] + wmax[ok]) * 0.5)
    hw_b = (wmax[ok] - wmin[ok]) * 0.5
    hw = np.interp(t, centers[ok], hw_b)
    floor = max(float(np.max(hw_b)) * 0.05, 1e-9)
    return np.abs(w - mid), np.maximum(hw, floor)


def edge_factor(t, w, bins=12):
    """
    0 on the (possibly curved / off-centre) midrib, 1 on the outline.
    The leaf is cut into slices along t; in each slice the midrib is the middle
    of the min/max cross offset and the half width is half that range.
    """
    n = len(t)
    if n == 0:
        return np.zeros(0)
    bins = max(1, int(bins))
    idx = np.minimum((t * bins).astype(np.int64), bins - 1)

    wmin = np.full(bins, np.nan)
    wmax = np.full(bins, np.nan)
    for b in range(bins):
        sel = idx == b
        if np.any(sel):
            wmin[b] = w[sel].min()
            wmax[b] = w[sel].max()

    centers = (np.arange(bins) + 0.5) / bins
    ok = ~np.isnan(wmin)
    if not np.any(ok):
        return np.zeros(n)
    mid_b = (wmin[ok] + wmax[ok]) * 0.5
    hw_b = (wmax[ok] - wmin[ok]) * 0.5

    mid = np.interp(t, centers[ok], mid_b)
    hw = np.interp(t, centers[ok], hw_b)
    # very narrow slices (tip / petiole) must not blow up to 1 from noise
    floor = max(float(np.max(hw_b)) * 0.05, 1e-9)
    return np.clip(np.abs(w - mid) / np.maximum(hw, floor), 0.0, 1.0)


# ---------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------

def compute_detail_bending(co, loop_vert, poly_start, poly_total, uvs, params,
                           island_is_stem=None, island_of_poly=None, island_count=None):
    """
    co         : (V,3) vertex positions (object space)
    loop_vert  : (L,) vertex index per loop
    poly_start, poly_total : (P,) polygon loop ranges
    uvs        : (L,2) or None
    island_is_stem : optional callable(island_index, loop_indices) -> bool
    Returns dict with 'r','g','b' (L,) float arrays and 'islands' count.
    """
    p = params
    n_loops = len(loop_vert)
    loop_poly = build_loop_poly(poly_start, poly_total, n_loops)

    use_uv = uvs is not None and p.island_mode == 'UV'
    if island_of_poly is None:
        island_of_poly, island_count = build_face_islands(
            loop_vert, poly_start, poly_total, uvs if use_uv else None)
    loop_island = island_of_poly[loop_poly]

    segs = build_boundary_segments(loop_vert, poly_start, poly_total) if p.r_mode in ('BOUNDARY', 'AUTO') else None
    seg_island = loop_island[segs[:, 0]] if segs is not None and len(segs) else None
    border_verts = np.unique(loop_vert[segs.ravel()]) if seg_island is not None else np.zeros(0, dtype=np.int64)
    n_split = 0
    n_border = 0

    pos = co[loop_vert]
    root = np.asarray(p.root, dtype=np.float64)

    # global root-based gradients (per loop, through its vertex)
    rd = np.linalg.norm(pos - root, axis=1)
    rd_max = rd.max() if n_loops else 0.0
    root_dist = rd / rd_max if rd_max > 1e-12 else np.zeros(n_loops)
    z = pos[:, 2] - root[2]
    z_max = z.max() if n_loops else 0.0
    height = np.clip(z / z_max, 0.0, 1.0) if z_max > 1e-12 else np.zeros(n_loops)

    r = np.zeros(n_loops)
    g = np.zeros(n_loops)
    leaf_t = np.zeros(n_loops)
    is_stem_loop = np.zeros(n_loops, dtype=bool)

    rng = random.Random(p.seed)
    order = np.argsort(loop_island, kind='stable')
    bounds = np.searchsorted(loop_island[order], np.arange(island_count + 1))

    for k in range(island_count):
        L = order[bounds[k]:bounds[k + 1]]
        g_val = p.g_min + rng.random() * (p.g_max - p.g_min)
        if len(L) == 0:
            continue
        g[L] = g_val

        if island_is_stem is not None and island_is_stem(k, L):
            is_stem_loop[L] = True
            continue

        if use_uv:
            pts2 = uvs[L].astype(np.float64)
            axis_mode = p.axis_mode
        else:
            pts2 = _flatten_3d(pos[L])
            axis_mode = 'AUTO'

        if len(np.unique(np.round(pts2, 6), axis=0)) < 3:
            leaf_t[L] = root_dist[L]
            continue

        t, w = leaf_coordinates(pts2, pos[L], root, axis_mode)
        leaf_t[L] = t

        e = None
        if p.r_mode in ('BOUNDARY', 'AUTO') and seg_island is not None:
            S = np.nonzero(seg_island == k)[0]
            if len(S):
                if use_uv:
                    a = uvs[segs[S, 0]].astype(np.float64)
                    b2 = uvs[segs[S, 1]].astype(np.float64)
                else:
                    loc = {int(l): i for i, l in enumerate(L)}
                    a = pts2[[loc[int(x)] for x in segs[S, 0]]]
                    b2 = pts2[[loc[int(x)] for x in segs[S, 1]]]
                if p.r_mode == 'AUTO' and is_split_leaf(
                        pts2, a, b2, loop_vert[L], border_verts, p.split_ratio, p.min_interior):
                    S = []
                    n_split += 1
            if len(S):
                n_border += 1
                d_edge = point_segment_distance(pts2, a, b2)
                d_mid, _hw = midrib_frame(t, w, p.r_bins)
                tot = d_mid + d_edge
                e = np.where(tot > 1e-12, d_mid / np.maximum(tot, 1e-12), 1.0)
                e[d_edge <= 1e-9] = 1.0              # exactly on the open border
        if e is None:
            e = edge_factor(t, w, p.r_bins)
        if p.r_tip > 0.0:
            e = np.maximum(e, np.clip((t - (1.0 - p.r_tip)) / p.r_tip, 0.0, 1.0))
        e = e ** max(p.r_falloff, 1e-3)
        if p.r_base_fade > 0.0:
            e = e * np.clip(t / p.r_base_fade, 0.0, 1.0)
        r[L] = np.clip(e * p.r_strength, 0.0, 1.0)

    # blue
    if p.b_mode == 'ROOT_DISTANCE':
        bt = root_dist
    elif p.b_mode == 'HEIGHT':
        bt = height
    elif p.b_mode == 'LEAF_X_ROOT':
        bt = leaf_t * root_dist
        bt = np.where(is_stem_loop, root_dist, bt)
    else:  # LEAF
        bt = np.where(is_stem_loop, root_dist, leaf_t)

    if p.b_start > 0.0:
        bt = np.clip((bt - p.b_start) / max(1.0 - p.b_start, 1e-6), 0.0, 1.0)
    bt = bt ** max(p.b_gamma, 1e-3)
    b = p.b_min + bt * (p.b_max - p.b_min)

    return {'r': r, 'g': g, 'b': b, 'islands': island_count,
            'split_leaves': n_split, 'border_leaves': n_border}


# ---------------------------------------------------------------------
# Grass Patch (grayscale root-to-tip vertex deformation mask)
# ---------------------------------------------------------------------

class GrassPatchParams:
    """Plain container for Grass Patch generator settings."""

    def __init__(self, **kw):
        self.gradient_mode = 'PER_BLADE_Z'  # 'PER_BLADE_Z' | 'GLOBAL_Z' | 'PER_BLADE_AXIS' | 'UV_V_UP' | 'UV_V_DOWN'
        self.island_mode = 'UV'             # 'UV' | 'MESH'
        self.root = np.zeros(3)             # plant root position (object local space)

        self.base_black = 0.0               # bottom fraction clamped to 0.0 (black root lock)
        self.tip_white = 1.0                # upper fraction clamped to 1.0 (full white tip)
        self.gamma = 1.0                    # power curve from root to tip
        self.min_value = 0.0                # minimum grayscale output
        self.max_value = 1.0                # maximum grayscale output
        self.invert = False                 # flip 0 <-> 1

        self.tip_variation = 0.0            # per-blade random attenuation at tip (0 = uniform)
        self.seed = 1

        for k, v in kw.items():
            setattr(self, k, v)


def _normalize_span(values):
    """Normalize a 1D array to [0.0, 1.0]; flat spans return zeros."""
    if len(values) == 0:
        return np.zeros(0, dtype=np.float64)
    vmin = float(values.min())
    vmax = float(values.max())
    span = vmax - vmin
    if span <= 1e-12:
        return np.zeros(len(values), dtype=np.float64)
    return (values - vmin) / span


def compute_grass_patch(co, loop_vert, poly_start, poly_total, uvs, params,
                        island_of_poly=None, island_count=None):
    """
    Compute per-loop grayscale (0 = black root, 1 = white tip) for CryEngine Grass Patch
    vertex deformation.
    Returns dict with 'value' (L,) float array and 'islands' count.
    """
    p = params
    n_loops = len(loop_vert)
    if n_loops == 0:
        return {'value': np.zeros(0, dtype=np.float64), 'islands': 0}

    pos = co[loop_vert]
    root = np.asarray(p.root, dtype=np.float64)

    need_islands = (p.gradient_mode != 'GLOBAL_Z') or (p.tip_variation > 0.0)
    use_uv = uvs is not None and p.island_mode == 'UV'

    if need_islands:
        loop_poly = build_loop_poly(poly_start, poly_total, n_loops)
        if island_of_poly is None:
            island_of_poly, island_count = build_face_islands(
                loop_vert, poly_start, poly_total, uvs if use_uv else None)
        loop_island = island_of_poly[loop_poly]
        order = np.argsort(loop_island, kind='stable')
        bounds = np.searchsorted(loop_island[order], np.arange(island_count + 1))

    t = np.zeros(n_loops, dtype=np.float64)
    mode = p.gradient_mode
    if mode in ('UV_V_UP', 'UV_V_DOWN') and uvs is None:
        mode = 'PER_BLADE_Z'

    if mode == 'GLOBAL_Z':
        z = pos[:, 2] - root[2]
        z_max = float(z.max())
        t = np.clip(z / z_max, 0.0, 1.0) if z_max > 1e-12 else np.zeros(n_loops, dtype=np.float64)
    else:
        for k in range(island_count):
            L = order[bounds[k]:bounds[k + 1]]
            if len(L) == 0:
                continue

            if mode == 'PER_BLADE_Z':
                t[L] = _normalize_span(pos[L, 2])
            elif mode == 'UV_V_UP':
                t[L] = _normalize_span(uvs[L, 1].astype(np.float64))
            elif mode == 'UV_V_DOWN':
                t[L] = _normalize_span(-uvs[L, 1].astype(np.float64))
            else:  # PER_BLADE_AXIS
                pts2 = uvs[L].astype(np.float64) if use_uv else _flatten_3d(pos[L])
                if len(np.unique(np.round(pts2, 6), axis=0)) < 3:
                    t[L] = _normalize_span(pos[L, 2])
                    continue

                c, major, _ = _pca_2d(pts2)
                s = (pts2 - c) @ major
                z = pos[L, 2]
                corr_z = float(np.sum((s - s.mean()) * (z - z.mean())))
                if abs(corr_z) > 1e-12:
                    if corr_z < 0.0:
                        s = -s
                else:
                    d = np.linalg.norm(pos[L] - root, axis=1)
                    if float(np.sum((s - s.mean()) * (d - d.mean()))) < 0.0:
                        s = -s
                t[L] = _normalize_span(s)

    if p.tip_white <= p.base_black + 1e-6:
        t = np.where(t > p.base_black, 1.0, 0.0)
    else:
        t = np.clip((t - p.base_black) / (p.tip_white - p.base_black), 0.0, 1.0)

    t = t ** max(p.gamma, 1e-3)

    if p.tip_variation > 0.0 and need_islands:
        tv = min(max(float(p.tip_variation), 0.0), 1.0)
        rng = random.Random(p.seed)
        for k in range(island_count):
            L = order[bounds[k]:bounds[k + 1]]
            scale = 1.0 - rng.random() * tv
            if len(L):
                t[L] *= scale

    if p.invert:
        t = 1.0 - t

    val = np.clip(p.min_value + t * (p.max_value - p.min_value), 0.0, 1.0)
    return {'value': val, 'islands': int(island_count) if need_islands else 1}


# ---------------------------------------------------------------------
# Merged Mesh (rope helper dummy centerline positions)
# ---------------------------------------------------------------------

class MergedMeshParams:
    """Plain container for Merged Mesh dummy generator settings."""

    def __init__(self, **kw):
        self.mode = 'WHOLE'             # 'WHOLE' | 'PER_BLADE'
        self.island_mode = 'UV'         # 'UV' | 'MESH'
        self.axis_mode = 'HEIGHT_Z'     # 'HEIGHT_Z' | 'BLADE_AXIS'
        self.points = 3                 # dummies per branch chain (>= 2)
        self.base_offset = 0.0          # inset fraction from bottom
        self.tip_offset = 0.0           # inset fraction from top

        for k, v in kw.items():
            setattr(self, k, v)


def _branch_centerline_points(v_co, points, axis_mode='HEIGHT_Z', base_offset=0.0, tip_offset=0.0):
    """Sample `points` positions along the surface centerline of `v_co` (V, 3)."""
    n_pts = max(2, int(points))
    if len(v_co) == 0:
        return np.zeros((n_pts, 3), dtype=np.float64)

    if axis_mode == 'BLADE_AXIS' and len(v_co) >= 3:
        c = v_co.mean(axis=0)
        x = v_co - c
        cov = x.T @ x / len(v_co)
        _w, v = np.linalg.eigh(cov)
        s = x @ v[:, -1]
        z = v_co[:, 2]
        if float(np.sum((s - s.mean()) * (z - z.mean()))) < 0.0:
            s = -s
        t = _normalize_span(s)
    else:
        t = _normalize_span(v_co[:, 2])

    if float(t.max() - t.min()) <= 1e-12:
        return np.tile(v_co.mean(axis=0), (n_pts, 1))

    n_bins = max(12, n_pts * 4)
    idx = np.minimum((t * n_bins).astype(np.int64), n_bins - 1)
    slice_t = []
    slice_pos = []
    for b in range(n_bins):
        sel = idx == b
        if np.any(sel):
            slice_t.append(float(t[sel].mean()))
            slice_pos.append(v_co[sel].mean(axis=0))

    if len(slice_t) == 0:
        return np.tile(v_co.mean(axis=0), (n_pts, 1))

    st = np.asarray(slice_t, dtype=np.float64)
    sp = np.asarray(slice_pos, dtype=np.float64)

    t0 = min(max(float(base_offset), 0.0), 0.49)
    t1 = max(min(1.0 - float(tip_offset), 1.0), t0 + 1e-4)
    targets = np.linspace(t0, t1, n_pts)

    out = np.empty((n_pts, 3), dtype=np.float64)
    for ax in range(3):
        out[:, ax] = np.interp(targets, st, sp[:, ax])
    return out


def compute_merged_mesh_dummies(co, loop_vert, poly_start, poly_total, uvs, params,
                                island_of_poly=None, island_count=None):
    """
    Compute helper dummy positions (in object local space) for CryEngine Merged Meshes
    rope chains (`branch1_1`, `branch1_2`, `branch1_3`, ...).
    Returns dict with 'branches' (list of (points, 3) arrays) and 'islands' count.
    """
    if len(co) == 0 or len(loop_vert) == 0:
        return {'branches': [], 'islands': 0}

    p = params
    if p.mode == 'WHOLE':
        pts = _branch_centerline_points(
            co, p.points, p.axis_mode, p.base_offset, p.tip_offset)
        return {'branches': [pts], 'islands': 1}

    use_uv = uvs is not None and p.island_mode == 'UV'
    loop_poly = build_loop_poly(poly_start, poly_total, len(loop_vert))
    if island_of_poly is None:
        island_of_poly, island_count = build_face_islands(
            loop_vert, poly_start, poly_total, uvs if use_uv else None)

    loop_island = island_of_poly[loop_poly]
    order = np.argsort(loop_island, kind='stable')
    bounds = np.searchsorted(loop_island[order], np.arange(island_count + 1))

    branches = []
    for k in range(island_count):
        L = order[bounds[k]:bounds[k + 1]]
        if len(L) == 0:
            continue
        u_verts = np.unique(loop_vert[L])
        pts = _branch_centerline_points(
            co[u_verts], p.points, p.axis_mode, p.base_offset, p.tip_offset)
        branches.append(pts)

    return {'branches': branches, 'islands': len(branches)}


# ---------------------------------------------------------------------
# Touch Bending (vertex-snapped branch dummies + UV instancing)
# ---------------------------------------------------------------------

class TouchBendingParams:
    """Plain container for Touch Bending dummy generator settings."""

    def __init__(self, **kw):
        self.mode = 'UNIQUE_UV'         # 'UNIQUE_UV' | 'PER_BLADE' | 'WHOLE'
        self.island_mode = 'UV'         # 'UV' | 'MESH'
        self.axis_mode = 'AUTO'         # 'AUTO' | 'UV_V_UP' | 'UV_V_DOWN'
        self.root = np.zeros(3)         # plant root position (object local space)
        self.points = 3                 # dummies per branch (CryEngine min = 3)
        self.max_branches = 0           # 0 = all groups, > 0 = top N groups by leaf count
        self.uv_overlap = 0.5           # UV bbox overlap ratio to group instanced leaves
        self.base_offset = 0.0          # inset fraction from base
        self.tip_offset = 0.0           # inset fraction from tip

        for k, v in kw.items():
            setattr(self, k, v)


def _uv_bbox_overlap(box_a, box_b):
    """Overlap ratio relative to the smaller UV shell bounding box."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    area_a = max(ax1 - ax0, 0.0) * max(ay1 - ay0, 0.0)
    area_b = max(bx1 - bx0, 0.0) * max(by1 - by0, 0.0)
    min_area = min(area_a, area_b)
    if min_area <= 1e-12:
        ca = ((ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5)
        cb = ((bx0 + bx1) * 0.5, (by0 + by1) * 0.5)
        return 1.0 if (abs(ca[0] - cb[0]) <= 1e-3 and abs(ca[1] - cb[1]) <= 1e-3) else 0.0
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    return (ix * iy) / min_area


def _snap_branch_to_vertices(co, loop_vert, L, uvs, use_uv, root, axis_mode,
                             points, base_offset=0.0, tip_offset=0.0):
    """Pick `points` vertices along a leaf/mesh and snap dummy positions exactly to them."""
    n_pts = max(2, int(points))
    pos_L = co[loop_vert[L]]
    pts2 = uvs[L].astype(np.float64) if use_uv else _flatten_3d(pos_L)

    if len(np.unique(np.round(pts2, 6), axis=0)) >= 3:
        t_L, w_L = leaf_coordinates(pts2, pos_L, root, axis_mode if use_uv else 'AUTO')
        d_mid_L, hw_L = midrib_frame(t_L, w_L, bins=8)
        lat_L = np.clip(d_mid_L / np.maximum(hw_L, 1e-9), 0.0, 1.0)
    else:
        t_L = _normalize_span(pos_L[:, 2])
        lat_L = np.zeros(len(L), dtype=np.float64)

    lv_L = loop_vert[L]
    u_verts, inv = np.unique(lv_L, return_inverse=True)
    n_u = len(u_verts)
    counts = np.bincount(inv, minlength=n_u).astype(np.float64)
    v_t = np.bincount(inv, weights=t_L, minlength=n_u) / np.maximum(counts, 1.0)
    v_lat = np.bincount(inv, weights=lat_L, minlength=n_u) / np.maximum(counts, 1.0)

    t0 = min(max(float(base_offset), 0.0), 0.49)
    t1 = max(min(1.0 - float(tip_offset), 1.0), t0 + 1e-4)
    targets = np.linspace(t0, t1, n_pts)

    used = np.zeros(n_u, dtype=bool)
    chosen_verts = []
    chosen_pts = []
    for t_i in targets:
        score = np.abs(v_t - t_i) + 0.25 * v_lat
        avail = ~used
        if np.any(avail):
            masked = np.where(avail, score, np.inf)
            best = int(np.argmin(masked))
        else:
            best = int(np.argmin(score))
        used[best] = True
        v_idx = int(u_verts[best])
        chosen_verts.append(v_idx)
        chosen_pts.append(co[v_idx].copy())

    return np.asarray(chosen_pts, dtype=np.float64), chosen_verts


def compute_touch_bending_dummies(co, loop_vert, poly_start, poly_total, uvs, params,
                                  island_of_poly=None, island_count=None):
    """
    Compute vertex-snapped helper dummy positions (in object local space) for CryEngine
    Touch Bending (`branch1_1..3`, `branch2_1..3`, ...).
    In `UNIQUE_UV` mode, leaves sharing the same UV shell are grouped so only one
    representative branch is generated per UV instance group.
    Returns dict with 'branches', 'vert_indices', 'islands', 'uv_groups'.
    """
    if len(co) == 0 or len(loop_vert) == 0:
        return {'branches': [], 'vert_indices': [], 'islands': 0, 'uv_groups': 0}

    p = params
    root = np.asarray(p.root, dtype=np.float64)
    use_uv = uvs is not None and p.island_mode == 'UV'

    if p.mode == 'WHOLE':
        all_L = np.arange(len(loop_vert), dtype=np.int64)
        pts, v_ids = _snap_branch_to_vertices(
            co, loop_vert, all_L, uvs, use_uv, root, p.axis_mode,
            p.points, p.base_offset, p.tip_offset)
        return {'branches': [pts], 'vert_indices': [v_ids], 'islands': 1, 'uv_groups': 1}

    loop_poly = build_loop_poly(poly_start, poly_total, len(loop_vert))
    if island_of_poly is None:
        island_of_poly, island_count = build_face_islands(
            loop_vert, poly_start, poly_total, uvs if use_uv else None)

    loop_island = island_of_poly[loop_poly]
    order = np.argsort(loop_island, kind='stable')
    bounds = np.searchsorted(loop_island[order], np.arange(island_count + 1))

    island_loops = []
    for k in range(island_count):
        L = order[bounds[k]:bounds[k + 1]]
        if len(L) > 0:
            island_loops.append(L)

    if p.mode == 'UNIQUE_UV' and uvs is not None and len(island_loops):
        groups = []  # each: {'box': (u0,v0,u1,v1), 'members': [L, ...], 'first_idx': int}
        for idx_k, L in enumerate(island_loops):
            uv_k = uvs[L]
            box_k = (float(uv_k[:, 0].min()), float(uv_k[:, 1].min()),
                     float(uv_k[:, 0].max()), float(uv_k[:, 1].max()))
            placed = False
            for grp in groups:
                if _uv_bbox_overlap(box_k, grp['box']) >= p.uv_overlap:
                    grp['members'].append(L)
                    placed = True
                    break
            if not placed:
                groups.append({'box': box_k, 'members': [L], 'first_idx': idx_k})

        groups.sort(key=lambda g: (-len(g['members']), g['first_idx']))
        uv_group_count = len(groups)
        selected_loops = [
            max(grp['members'], key=lambda arr: len(np.unique(loop_vert[arr])))
            for grp in groups
        ]
    else:
        selected_loops = island_loops
        uv_group_count = len(selected_loops)

    if p.max_branches > 0:
        selected_loops = selected_loops[:int(p.max_branches)]

    branches = []
    vert_indices = []
    for L in selected_loops:
        pts, v_ids = _snap_branch_to_vertices(
            co, loop_vert, L, uvs, use_uv, root, p.axis_mode,
            p.points, p.base_offset, p.tip_offset)
        branches.append(pts)
        vert_indices.append(v_ids)

    return {
        'branches': branches,
        'vert_indices': vert_indices,
        'islands': int(island_count),
        'uv_groups': int(uv_group_count),
    }
