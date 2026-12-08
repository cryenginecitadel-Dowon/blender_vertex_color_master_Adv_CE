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
