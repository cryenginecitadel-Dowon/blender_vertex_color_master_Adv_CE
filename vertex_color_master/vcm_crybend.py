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

"""CryEngine vegetation Detail Bending - automatic RGB vertex color painting."""

import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from mathutils import Vector

from .vcm_helpers import (
    get_active_color_attribute,
    create_color_attribute,
    ensure_corner_domain_for_paint,
    set_active_color_attribute,
    get_isolated_channel_ids,
)
from .vcm_crybend_core import BendParams, compute_detail_bending


island_mode_items = (
    ('UV', "UV Shell", "One leaf = faces connected in 3D AND continuous in UV (recommended)"),
    ('MESH', "Mesh Island", "One leaf = connected mesh part (ignores UVs)"),
)

axis_mode_items = (
    ('AUTO', "Auto", "Leaf direction from the UV shell shape; base = end nearest the plant root"),
    ('UV_V_UP', "UV V Up", "Leaves are laid out in UV with the stem at the bottom and the tip at the top"),
    ('UV_V_DOWN', "UV V Down", "Leaves are laid out in UV with the tip at the bottom"),
)

root_mode_items = (
    ('BOTTOM_CENTER', "Bottom Center", "Center of the bounding box at its lowest Z"),
    ('ORIGIN', "Object Origin", "Object origin"),
    ('CURSOR', "3D Cursor", "3D cursor location"),
)

blue_mode_items = (
    ('LEAF', "Per Leaf", "Each leaf: 0 at its base, 1 at its tip"),
    ('LEAF_X_ROOT', "Leaf x Root Distance", "Per-leaf gradient scaled by distance from the root"),
    ('ROOT_DISTANCE', "Root Distance", "Distance from the root over the whole plant"),
    ('HEIGHT', "Height (Z)", "Height above the root over the whole plant"),
)


def _read_color_buffer(attr, n):
    buf = np.empty(n * 4, dtype=np.float32)
    for prop in ('color_srgb', 'color'):
        try:
            attr.data.foreach_get(prop, buf)
            return buf, prop
        except (AttributeError, TypeError, RuntimeError):
            continue
    raise RuntimeError("Cannot read color attribute data")


def _paint_mask_loops(mesh, loop_vert, poly_start, poly_total):
    n = len(loop_vert)
    if mesh.use_paint_mask:
        sel = np.empty(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get('select', sel)
        mask = np.zeros(n, dtype=bool)
        for p in np.nonzero(sel)[0]:
            mask[poly_start[p]:poly_start[p] + poly_total[p]] = True
        return mask
    if mesh.use_paint_mask_vertex:
        vsel = np.empty(len(mesh.vertices), dtype=bool)
        mesh.vertices.foreach_get('select', vsel)
        return vsel[loop_vert]
    return None


class VERTEXCOLORMASTER_OT_CryDetailBending(bpy.types.Operator):
    """Automatically paint CryEngine Detail Bending vertex colors.
R = leaf edge flutter, G = per-leaf phase, B = bending from leaf base to tip"""
    bl_idname = 'vertexcolormaster.cry_detail_bending'
    bl_label = 'VCM CryEngine Detail Bending'
    bl_options = {'REGISTER', 'UNDO'}

    # --- channels ---
    write_r: BoolProperty(name="R", default=True, description="Write Red (edge flutter)")
    write_g: BoolProperty(name="G", default=True, description="Write Green (per-leaf phase)")
    write_b: BoolProperty(name="B", default=True, description="Write Blue (bending)")
    other_channels: EnumProperty(
        name="Unchecked Channels",
        items=(
            ('CLEAR', "Clear to 0", "Channels that are not checked are set to 0 (black)"),
            ('KEEP', "Keep", "Channels that are not checked keep their current values"),
        ),
        default='CLEAR',
        description="What happens to the R/G/B channels that are switched off",
    )
    raw_values: BoolProperty(
        name="Exact Byte Values",
        default=True,
        description="Write values as stored bytes (1.0 = 255) so the engine reads exactly what is painted",
    )

    # --- leaf detection ---
    island_mode: EnumProperty(name="Leaf Detection", items=island_mode_items, default='UV')
    axis_mode: EnumProperty(name="Leaf Direction", items=axis_mode_items, default='AUTO')
    root_mode: EnumProperty(name="Root Point", items=root_mode_items, default='BOTTOM_CENTER')
    stem_vgroup: StringProperty(
        name="Stem Vertex Group",
        default="",
        description="Optional: leaves in this vertex group are treated as stem/trunk (R = 0, B = root distance)",
    )

    # --- red ---
    r_mode: EnumProperty(
        name="Edge Detection",
        items=(
            ('AUTO', "Auto", "Per leaf: split / slit leaves use Leaf Width, solid leaves use Mesh Border"),
            ('BOUNDARY', "Mesh Border", "Vertices on the open mesh border get full red; "
                                        "inside, red follows midrib distance vs. border distance"),
            ('WIDTH', "Leaf Width", "Red from the local leaf width (midrib 0 -> widest point 1)"),
        ),
        default='AUTO',
    )
    split_ratio: FloatProperty(
        name="Split Sensitivity", default=1.6, min=1.0, max=5.0,
        description="Auto: a leaf whose open border is longer than its outline by this factor "
                    "is treated as split (lower = more leaves count as split)",
    )
    min_interior: FloatProperty(
        name="Min Interior Verts", default=0.15, min=0.0, max=1.0, subtype='FACTOR',
        description="Auto: leaves with fewer inner (non-border) vertices than this are treated as split",
    )
    r_falloff: FloatProperty(name="Falloff", default=1.5, min=0.1, max=8.0,
                             description="Curve from midrib (0) to edge (1). Higher = darker leaf center")
    r_strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    r_base_fade: FloatProperty(name="Base Fade", default=0.1, min=0.0, max=1.0, subtype='FACTOR',
                               description="Fade red out toward the leaf base / petiole")
    r_tip: FloatProperty(name="Tip Size", default=0.1, min=0.0, max=1.0, subtype='FACTOR',
                         description="Portion of the leaf tip that is treated as edge")
    r_bins: IntProperty(name="Width Samples", default=12, min=1, max=64,
                        description="Slices along the leaf used to find the midrib and local width")

    # --- green ---
    g_min: FloatProperty(name="Min", default=0.0, min=0.0, max=1.0, subtype='FACTOR')
    g_max: FloatProperty(name="Max", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    seed: IntProperty(name="Seed", default=1, min=0, max=100000)

    # --- blue ---
    b_mode: EnumProperty(name="Gradient", items=blue_mode_items, default='LEAF')
    b_start: FloatProperty(name="Start", default=0.0, min=0.0, max=0.95, subtype='FACTOR',
                           description="Part of the leaf near the base that stays black")
    b_gamma: FloatProperty(name="Gamma", default=1.0, min=0.1, max=8.0)
    b_min: FloatProperty(name="Min", default=0.0, min=0.0, max=1.0, subtype='FACTOR')
    b_max: FloatProperty(name="Max", default=1.0, min=0.0, max=1.0, subtype='FACTOR')

    def draw(self, context):
        layout = self.layout

        row = layout.row(align=True)
        row.label(text="Write")
        row.prop(self, 'write_r', toggle=True)
        row.prop(self, 'write_g', toggle=True)
        row.prop(self, 'write_b', toggle=True)
        layout.prop(self, 'other_channels', text="Unchecked")
        layout.prop(self, 'raw_values')

        box = layout.box()
        box.label(text="Leaf Detection")
        col = box.column(align=True)
        col.prop(self, 'island_mode', text="Leaf")
        col.prop(self, 'axis_mode', text="Direction")
        col.prop(self, 'root_mode', text="Root")
        obj = context.active_object
        if obj is not None:
            col.prop_search(self, 'stem_vgroup', obj, 'vertex_groups', text="Stem")

        box = layout.box()
        box.label(text="R - Edge Flutter")
        col = box.column(align=True)
        col.enabled = self.write_r
        col.prop(self, 'r_mode', text="")
        if self.r_mode == 'AUTO':
            sub = col.column(align=True)
            sub.prop(self, 'split_ratio')
            sub.prop(self, 'min_interior', slider=True)
        col.prop(self, 'r_strength', slider=True)
        col.prop(self, 'r_falloff')
        col.prop(self, 'r_base_fade', slider=True)
        col.prop(self, 'r_tip', slider=True)
        col.prop(self, 'r_bins')

        box = layout.box()
        box.label(text="G - Leaf Phase")
        col = box.column(align=True)
        col.enabled = self.write_g
        row = col.row(align=True)
        row.prop(self, 'g_min', slider=True)
        row.prop(self, 'g_max', slider=True)
        col.prop(self, 'seed')

        box = layout.box()
        box.label(text="B - Bending")
        col = box.column(align=True)
        col.enabled = self.write_b
        col.prop(self, 'b_mode', text="")
        col.prop(self, 'b_start', slider=True)
        col.prop(self, 'b_gamma')
        row = col.row(align=True)
        row.prop(self, 'b_min', slider=True)
        row.prop(self, 'b_max', slider=True)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def _root_point(self, context, obj, co):
        if self.root_mode == 'ORIGIN' or len(co) == 0:
            return np.zeros(3)
        if self.root_mode == 'CURSOR':
            p = obj.matrix_world.inverted() @ context.scene.cursor.location
            return np.array(p[:])
        mn = co.min(axis=0)
        mx = co.max(axis=0)
        return np.array([(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, mn[2]])

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data

        if not (self.write_r or self.write_g or self.write_b):
            self.report({'WARNING'}, "No channel selected")
            return {'CANCELLED'}

        n_verts = len(mesh.vertices)
        n_loops = len(mesh.loops)
        n_polys = len(mesh.polygons)
        if n_polys == 0:
            self.report({'ERROR'}, "Mesh has no faces")
            return {'CANCELLED'}

        # --- target color attribute ---
        attr = get_active_color_attribute(mesh)
        if attr is not None and get_isolated_channel_ids(attr) is not None:
            self.report({'ERROR'}, "Apply or discard the isolated channel first")
            return {'CANCELLED'}
        if attr is None:
            attr = create_color_attribute(mesh, name="Col", domain='CORNER', data_type='BYTE_COLOR')
        attr = ensure_corner_domain_for_paint(mesh, attr)
        set_active_color_attribute(mesh, attr)

        # --- gather mesh data ---
        co = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(n_verts, 3)
        loop_vert = np.empty(n_loops, dtype=np.int64)
        mesh.loops.foreach_get('vertex_index', loop_vert)
        poly_start = np.empty(n_polys, dtype=np.int64)
        poly_total = np.empty(n_polys, dtype=np.int64)
        mesh.polygons.foreach_get('loop_start', poly_start)
        mesh.polygons.foreach_get('loop_total', poly_total)

        uvs = None
        uv_layer = mesh.uv_layers.active if mesh.uv_layers else None
        if uv_layer is not None:
            uvs = np.empty(n_loops * 2, dtype=np.float64)
            uv_layer.data.foreach_get('uv', uvs)
            uvs = uvs.reshape(n_loops, 2)
        island_mode = self.island_mode
        if uvs is None and island_mode == 'UV':
            island_mode = 'MESH'
            self.report({'INFO'}, "No UV map: using mesh islands and 3D shape")

        # --- optional stem vertex group ---
        island_is_stem = None
        vg = obj.vertex_groups.get(self.stem_vgroup) if self.stem_vgroup else None
        if vg is not None:
            stem_vert = np.zeros(n_verts, dtype=bool)
            gi = vg.index
            for v in mesh.vertices:
                for g in v.groups:
                    if g.group == gi and g.weight > 0.5:
                        stem_vert[v.index] = True
                        break

            def island_is_stem(k, L, _sv=stem_vert, _lv=loop_vert):
                return float(np.mean(_sv[_lv[L]])) > 0.5

        params = BendParams(
            island_mode=island_mode,
            axis_mode=self.axis_mode,
            root=self._root_point(context, obj, co),
            r_falloff=self.r_falloff,
            r_strength=self.r_strength,
            r_base_fade=self.r_base_fade,
            r_tip=self.r_tip,
            r_bins=self.r_bins,
            r_mode=self.r_mode,
            split_ratio=self.split_ratio,
            min_interior=self.min_interior,
            g_min=self.g_min,
            g_max=self.g_max,
            seed=self.seed,
            b_mode=self.b_mode,
            b_start=self.b_start,
            b_gamma=self.b_gamma,
            b_min=self.b_min,
            b_max=self.b_max,
        )

        result = compute_detail_bending(
            co, loop_vert, poly_start, poly_total, uvs, params, island_is_stem=island_is_stem)

        # --- write ---
        buf, prop = _read_color_buffer(attr, n_loops)
        if not self.raw_values:
            prop = 'color'
            attr.data.foreach_get(prop, buf)
        colors = buf.reshape(n_loops, 4)

        mask = _paint_mask_loops(mesh, loop_vert, poly_start, poly_total)
        sel = slice(None) if mask is None else mask
        clear = self.other_channels == 'CLEAR'
        for idx, write, key in ((0, self.write_r, 'r'), (1, self.write_g, 'g'), (2, self.write_b, 'b')):
            if write:
                colors[sel, idx] = result[key][sel]
            elif clear:
                colors[sel, idx] = 0.0

        attr.data.foreach_set(prop, colors.ravel())
        mesh.update()
        if context.area:
            context.area.tag_redraw()

        msg = "Detail bending painted on {0} leaves".format(result['islands'])
        if self.write_r and self.r_mode == 'AUTO':
            msg += " (split: {0}, solid: {1})".format(result['split_leaves'], result['border_leaves'])
        self.report({'INFO'}, msg)
        return {'FINISHED'}
