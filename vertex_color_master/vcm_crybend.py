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

import re
import bpy
import bmesh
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
    get_color_attributes,
    get_active_color_attribute,
    create_color_attribute,
    remove_color_attribute,
    ensure_corner_domain_for_paint,
    set_active_color_attribute,
    get_isolated_channel_ids,
)
from .vcm_crybend_core import (
    BendParams,
    GrassPatchParams,
    MergedMeshParams,
    TouchBendingParams,
    compute_detail_bending,
    compute_grass_patch,
    compute_merged_mesh_dummies,
    compute_touch_bending_dummies,
)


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

grass_gradient_mode_items = (
    ('PER_BLADE_Z', "Per Blade Height", "Each grass blade/card: black (0) at its bottom, white (1) at its top"),
    ('GLOBAL_Z', "Patch Height (Z)", "Whole patch height from root/bottom (0) to tallest tip (1)"),
    ('PER_BLADE_AXIS', "Per Blade Length", "Along each blade's main axis (for tilted or curved blades)"),
    ('UV_V_UP', "UV V Up", "Each blade's UV V coordinate: bottom (0) to top (1)"),
    ('UV_V_DOWN', "UV V Down", "Each blade's UV V coordinate inverted: top (0) to bottom (1)"),
)

grass_alpha_mode_items = (
    ('KEEP', "Keep", "Keep existing vertex alpha values (preserves AO)"),
    ('SET_ONE', "Set to 1.0", "Set vertex alpha to 1.0 (white)"),
    ('COPY_BW', "Copy B&W", "Also write the grayscale gradient to the alpha channel"),
)

merged_mesh_mode_items = (
    ('WHOLE', "Whole Mesh", "One rope chain (branch1_1..N) for the whole mesh"),
    ('PER_BLADE', "Per Blade / Island", "One rope chain per grass blade / island (branch1_*, branch2_*, ...)"),
)

merged_mesh_axis_items = (
    ('HEIGHT_Z', "Height (Z)", "Place dummies from bottom Z to top Z along the surface centerline"),
    ('BLADE_AXIS', "Blade Axis", "Place dummies along the blade's main 3D axis (for leaning blades)"),
)

empty_display_items = (
    ('PLAIN_AXES', "Plain Axes", ""),
    ('CUBE', "Cube", ""),
    ('SPHERE', "Sphere", ""),
    ('ARROWS', "Arrows", ""),
)

touch_bending_mode_items = (
    ('UNIQUE_UV', "Unique UV Shells", "One branch per unique UV leaf group (CryEngine UV instancing, recommended)"),
    ('PER_BLADE', "Per Leaf / Island", "One branch per leaf island"),
    ('WHOLE', "Whole Mesh", "Single branch across the entire mesh (for authoring a single leaf)"),
)

tb_proxy_shape_items = (
    ('BOX', "Box", "Simple 6-face bounding box proxy (lowest poly)"),
    ('CYLINDER', "Cylinder", "Low-poly 8-sided cylinder proxy (good for round bushes)"),
    ('ICOSPHERE', "Icosphere", "Low-poly icosphere proxy"),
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


def _resolve_root_point(root_mode, context, obj, co):
    if root_mode == 'ORIGIN' or len(co) == 0:
        return np.zeros(3)
    if root_mode == 'CURSOR':
        p = obj.matrix_world.inverted() @ context.scene.cursor.location
        return np.array(p[:])
    mn = co.min(axis=0)
    mx = co.max(axis=0)
    return np.array([(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, mn[2]])


def _prepare_target_color_attr(mesh):
    attr = get_active_color_attribute(mesh)
    if attr is not None and get_isolated_channel_ids(attr) is not None:
        return None, "Apply or discard the isolated channel first"
    if attr is None:
        attr = create_color_attribute(mesh, name="Col", domain='CORNER', data_type='BYTE_COLOR')
    attr = ensure_corner_domain_for_paint(mesh, attr)
    set_active_color_attribute(mesh, attr)
    return attr, None


def _gather_mesh_arrays(mesh):
    n_verts = len(mesh.vertices)
    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)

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

    return co, loop_vert, poly_start, poly_total, uvs


class VERTEXCOLORMASTER_OT_CryGrassPatch(bpy.types.Operator):
    """Automatically paint black-to-white vertex colors for CryEngine Grass Patch vertex deformation.
Black (0) anchors roots to the ground; White (1) allows wind movement at the tips"""
    bl_idname = 'vertexcolormaster.cry_grass_patch'
    bl_label = 'VCM CryEngine Grass Patch'
    bl_options = {'REGISTER', 'UNDO'}

    gradient_mode: EnumProperty(name="Gradient", items=grass_gradient_mode_items, default='PER_BLADE_Z')
    island_mode: EnumProperty(name="Blade Detection", items=island_mode_items, default='UV')
    root_mode: EnumProperty(name="Root Level", items=root_mode_items, default='BOTTOM_CENTER')

    base_black: FloatProperty(
        name="Base Black", default=0.0, min=0.0, max=0.99, subtype='FACTOR',
        description="Bottom portion locked to pure black (0) to anchor roots",
    )
    tip_white: FloatProperty(
        name="Tip White", default=1.0, min=0.01, max=1.0, subtype='FACTOR',
        description="Upper position that reaches full white (1)",
    )
    gamma: FloatProperty(
        name="Gamma", default=1.0, min=0.1, max=8.0,
        description="Falloff curve from root (0) to tip (1). Higher = stiffer base",
    )
    min_value: FloatProperty(name="Min", default=0.0, min=0.0, max=1.0, subtype='FACTOR')
    max_value: FloatProperty(name="Max", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    invert: BoolProperty(
        name="Invert", default=False,
        description="Flip black and white",
    )

    tip_variation: FloatProperty(
        name="Tip Variation", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
        description="Random per-blade sway attenuation at tips while keeping roots black",
    )
    seed: IntProperty(name="Seed", default=1, min=0, max=100000)

    alpha_mode: EnumProperty(name="Alpha", items=grass_alpha_mode_items, default='KEEP')
    raw_values: BoolProperty(
        name="Exact Byte Values",
        default=True,
        description="Write values as stored bytes (1.0 = 255) so the engine reads exactly what is painted",
    )

    def draw(self, context):
        layout = self.layout

        layout.prop(self, 'gradient_mode')
        if self.gradient_mode != 'GLOBAL_Z' or self.tip_variation > 0.0:
            layout.prop(self, 'island_mode', text="Blade")
        if self.gradient_mode in {'GLOBAL_Z', 'PER_BLADE_AXIS'}:
            layout.prop(self, 'root_mode', text="Root")

        box = layout.box()
        box.label(text="Gradient")
        col = box.column(align=True)
        col.prop(self, 'base_black', slider=True)
        col.prop(self, 'tip_white', slider=True)
        col.prop(self, 'gamma')
        row = col.row(align=True)
        row.prop(self, 'min_value', slider=True)
        row.prop(self, 'max_value', slider=True)
        col.prop(self, 'invert')

        box = layout.box()
        box.label(text="Variation")
        col = box.column(align=True)
        col.prop(self, 'tip_variation', slider=True)
        sub = col.column(align=True)
        sub.enabled = self.tip_variation > 0.0
        sub.prop(self, 'seed')

        box = layout.box()
        box.label(text="Output")
        col = box.column(align=True)
        col.prop(self, 'alpha_mode')
        col.prop(self, 'raw_values')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data

        if len(mesh.polygons) == 0:
            self.report({'ERROR'}, "Mesh has no faces")
            return {'CANCELLED'}

        attr, err = _prepare_target_color_attr(mesh)
        if err is not None:
            self.report({'ERROR'}, err)
            return {'CANCELLED'}

        co, loop_vert, poly_start, poly_total, uvs = _gather_mesh_arrays(mesh)
        n_loops = len(loop_vert)

        gradient_mode = self.gradient_mode
        island_mode = self.island_mode
        if uvs is None:
            if gradient_mode in {'UV_V_UP', 'UV_V_DOWN'}:
                gradient_mode = 'PER_BLADE_Z'
                self.report({'INFO'}, "No UV map: using per-blade height")
            elif island_mode == 'UV':
                island_mode = 'MESH'

        params = GrassPatchParams(
            gradient_mode=gradient_mode,
            island_mode=island_mode,
            root=_resolve_root_point(self.root_mode, context, obj, co),
            base_black=self.base_black,
            tip_white=self.tip_white,
            gamma=self.gamma,
            min_value=self.min_value,
            max_value=self.max_value,
            invert=self.invert,
            tip_variation=self.tip_variation,
            seed=self.seed,
        )

        result = compute_grass_patch(co, loop_vert, poly_start, poly_total, uvs, params)
        val = result['value']

        buf, prop = _read_color_buffer(attr, n_loops)
        if not self.raw_values:
            prop = 'color'
            attr.data.foreach_get(prop, buf)
        colors = buf.reshape(n_loops, 4)

        mask = _paint_mask_loops(mesh, loop_vert, poly_start, poly_total)
        sel = slice(None) if mask is None else mask
        colors[sel, 0] = val[sel]
        colors[sel, 1] = val[sel]
        colors[sel, 2] = val[sel]
        if self.alpha_mode == 'SET_ONE':
            colors[sel, 3] = 1.0
        elif self.alpha_mode == 'COPY_BW':
            colors[sel, 3] = val[sel]

        attr.data.foreach_set(prop, colors.ravel())
        mesh.update()
        if context.area:
            context.area.tag_redraw()

        if gradient_mode == 'GLOBAL_Z' and self.tip_variation <= 0.0:
            self.report({'INFO'}, "Grass patch painted (whole patch height)")
        else:
            self.report({'INFO'}, "Grass patch painted on {0} blades".format(result['islands']))
        return {'FINISHED'}


def _find_branch_dummies(obj, prefix):
    """Return child Empty objects matching CryEngine branch naming (`<prefix><N>_<M>`)."""
    pat = re.compile(r'^' + re.escape(prefix) + r'\d+_\d+(?:\.\d+)?$')
    return [c for c in obj.children if c.type == 'EMPTY' and pat.match(c.name)]


class VERTEXCOLORMASTER_OT_CryMergedMeshDummies(bpy.types.Operator):
    """Generate CryEngine Merged Mesh helper dummies (branch1_1, branch1_2, branch1_3...)
aligned to the grass surface centerline and parented to the active mesh with scale (1, 1, 1)"""
    bl_idname = 'vertexcolormaster.cry_merged_mesh_dummies'
    bl_label = 'VCM CryEngine Merged Mesh Dummies'
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Mode", items=merged_mesh_mode_items, default='WHOLE')
    island_mode: EnumProperty(name="Blade Detection", items=island_mode_items, default='UV')
    axis_mode: EnumProperty(name="Axis", items=merged_mesh_axis_items, default='HEIGHT_Z')

    points: IntProperty(
        name="Points", default=3, min=2, max=16,
        description="Number of helper dummies per rope chain (3 = bottom, mid, top)",
    )
    prefix: StringProperty(
        name="Prefix", default="branch",
        description="CryEngine Merged Mesh dummy naming prefix (e.g. branch1_1, branch1_2, branch1_3)",
    )
    start_index: IntProperty(
        name="Start Index", default=1, min=1, max=999,
        description="Starting branch number (1 -> branch1_1)",
    )
    base_offset: FloatProperty(
        name="Base Offset", default=0.0, min=0.0, max=0.4, subtype='FACTOR',
        description="Move the bottom dummy slightly up from the absolute bottom",
    )
    tip_offset: FloatProperty(
        name="Tip Offset", default=0.0, min=0.0, max=0.4, subtype='FACTOR',
        description="Move the top dummy slightly inward from the absolute tip",
    )

    display_type: EnumProperty(name="Display", items=empty_display_items, default='CUBE')
    auto_size: BoolProperty(
        name="Auto Size", default=True,
        description="Automatically fit Empty display size to the mesh height (object scale stays 1, 1, 1)",
    )
    display_size: FloatProperty(
        name="Display Size", default=0.1, min=0.005, max=100.0,
        description="Viewport display size of the Empty (object scale stays 1, 1, 1)",
    )
    in_front: BoolProperty(
        name="In Front", default=True,
        description="Display helper dummies in front of the mesh in the viewport",
    )
    replace_existing: BoolProperty(
        name="Replace Existing", default=True,
        description="Remove existing branch*_* Empty children before generating new ones",
    )

    def draw(self, context):
        layout = self.layout

        layout.prop(self, 'mode')
        if self.mode == 'PER_BLADE':
            layout.prop(self, 'island_mode', text="Blade")
        layout.prop(self, 'axis_mode')

        box = layout.box()
        box.label(text="Chain")
        col = box.column(align=True)
        col.prop(self, 'points')
        row = col.row(align=True)
        row.prop(self, 'prefix')
        row.prop(self, 'start_index', text="Start")
        col.prop(self, 'base_offset', slider=True)
        col.prop(self, 'tip_offset', slider=True)

        box = layout.box()
        box.label(text="Display")
        col = box.column(align=True)
        col.prop(self, 'display_type')
        col.prop(self, 'auto_size')
        sub = col.column(align=True)
        sub.enabled = not self.auto_size
        sub.prop(self, 'display_size')
        col.prop(self, 'in_front')
        col.prop(self, 'replace_existing')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data

        if len(mesh.polygons) == 0:
            self.report({'ERROR'}, "Mesh has no faces")
            return {'CANCELLED'}

        co, loop_vert, poly_start, poly_total, uvs = _gather_mesh_arrays(mesh)
        prefix = self.prefix.strip() or "branch"

        if self.replace_existing:
            for child in _find_branch_dummies(obj, prefix):
                bpy.data.objects.remove(child, do_unlink=True)

        island_mode = self.island_mode
        if uvs is None and island_mode == 'UV':
            island_mode = 'MESH'

        params = MergedMeshParams(
            mode=self.mode,
            island_mode=island_mode,
            axis_mode=self.axis_mode,
            points=self.points,
            base_offset=self.base_offset,
            tip_offset=self.tip_offset,
        )
        result = compute_merged_mesh_dummies(
            co, loop_vert, poly_start, poly_total, uvs, params)
        branches = result['branches']

        disp_size = _compute_empty_display_size(co, self.auto_size, self.display_size)
        created = _spawn_branch_dummies(
            context, obj, branches, prefix, self.start_index,
            self.display_type, disp_size, self.in_front,
        )

        if context.area:
            context.area.tag_redraw()

        self.report({'INFO'}, "Created {0} dummies ({1} branch(es))".format(created, len(branches)))
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_CryMergedMeshClearDummies(bpy.types.Operator):
    """Remove CryEngine Merged Mesh helper dummies (branch*_* Empty children) from the active mesh"""
    bl_idname = 'vertexcolormaster.cry_merged_mesh_clear_dummies'
    bl_label = 'VCM Clear Merged Mesh Dummies'
    bl_options = {'REGISTER', 'UNDO'}

    prefix: StringProperty(
        name="Prefix", default="branch",
        description="CryEngine Merged Mesh dummy naming prefix to remove",
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        prefix = self.prefix.strip() or "branch"
        targets = _find_branch_dummies(obj, prefix)
        for child in targets:
            bpy.data.objects.remove(child, do_unlink=True)
        if context.area:
            context.area.tag_redraw()
        self.report({'INFO'}, "Removed {0} dummies".format(len(targets)))
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_CryClearVertexColors(bpy.types.Operator):
    """Remove all color attributes from the active mesh (recommended for Merged Meshes to save memory)"""
    bl_idname = 'vertexcolormaster.cry_clear_vertex_colors'
    bl_label = 'VCM Remove Vertex Colors'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        attrs = get_color_attributes(mesh)
        count = len(attrs) if attrs is not None else 0
        if attrs:
            for attr in list(attrs):
                remove_color_attribute(mesh, attr)
        mesh.update()
        if context.area:
            context.area.tag_redraw()
        self.report({'INFO'}, "Removed {0} color attribute(s)".format(count))
        return {'FINISHED'}


def _compute_empty_display_size(co, auto_size, manual_size):
    if auto_size and len(co):
        span = co.max(axis=0) - co.min(axis=0)
        h = float(span[2])
        dim = float(span.max())
        return max(h * 0.06, 0.005) if h > 1e-6 else max(dim * 0.05, 0.05)
    return manual_size


def _spawn_branch_dummies(context, obj, branches, prefix, start_index,
                          display_type, disp_size, in_front):
    collections = list(obj.users_collection) or [context.scene.collection]
    created = 0
    for b_idx, pts in enumerate(branches):
        b_num = start_index + b_idx
        for p_idx, pt in enumerate(pts):
            p_num = p_idx + 1
            name = "{0}{1}_{2}".format(prefix, b_num, p_num)
            empty = bpy.data.objects.new(name, None)
            empty.empty_display_type = display_type
            empty.empty_display_size = disp_size
            empty.show_in_front = in_front
            empty.parent = obj
            empty.matrix_parent_inverse.identity()
            empty.location = (float(pt[0]), float(pt[1]), float(pt[2]))
            empty.rotation_euler = (0.0, 0.0, 0.0)
            empty.scale = (1.0, 1.0, 1.0)
            for coll in collections:
                coll.objects.link(empty)
            created += 1
    return created


def _find_tb_proxy_objects(obj, proxy_name):
    pat = re.compile(r'^' + re.escape(proxy_name) + r'(?:\.\d+)?$')
    return [c for c in obj.children if c.type == 'MESH' and pat.match(c.name)]


class VERTEXCOLORMASTER_OT_CryTouchBendingDummies(bpy.types.Operator):
    """Generate CryEngine Touch Bending vertex-snapped helper dummies (branch1_1..3, branch2_1..3...).
By default creates one branch per unique UV leaf group so duplicated UV shells instance it"""
    bl_idname = 'vertexcolormaster.cry_touch_bending_dummies'
    bl_label = 'VCM CryEngine Touch Bending Dummies'
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Mode", items=touch_bending_mode_items, default='UNIQUE_UV')
    island_mode: EnumProperty(name="Leaf Detection", items=island_mode_items, default='UV')
    axis_mode: EnumProperty(name="Leaf Direction", items=axis_mode_items, default='AUTO')
    root_mode: EnumProperty(name="Root Point", items=root_mode_items, default='BOTTOM_CENTER')

    points: IntProperty(
        name="Points", default=3, min=3, max=16,
        description="Number of vertex-snapped dummies per branch (CryEngine requires at least 3)",
    )
    max_branches: IntProperty(
        name="Max Branches", default=0, min=0, max=64,
        description="Maximum branches to generate (0 = all unique UV groups; 1-2 recommended for optimization)",
    )
    uv_overlap: FloatProperty(
        name="UV Overlap", default=0.5, min=0.1, max=0.99, subtype='FACTOR',
        description="UV overlap threshold to treat leaves as instanced from the same UV shell",
    )
    prefix: StringProperty(
        name="Prefix", default="branch",
        description="CryEngine Touch Bending dummy naming prefix (e.g. branch1_1, branch1_2, branch1_3)",
    )
    start_index: IntProperty(
        name="Start Index", default=1, min=1, max=999,
        description="Starting branch number (1 -> branch1_1)",
    )
    base_offset: FloatProperty(
        name="Base Offset", default=0.0, min=0.0, max=0.4, subtype='FACTOR',
        description="Offset the base dummy slightly along the leaf before snapping to the nearest vertex",
    )
    tip_offset: FloatProperty(
        name="Tip Offset", default=0.0, min=0.0, max=0.4, subtype='FACTOR',
        description="Offset the tip dummy slightly inward before snapping to the nearest vertex",
    )

    display_type: EnumProperty(name="Display", items=empty_display_items, default='CUBE')
    auto_size: BoolProperty(
        name="Auto Size", default=True,
        description="Automatically fit Empty display size to the mesh height (object scale stays 1, 1, 1)",
    )
    display_size: FloatProperty(
        name="Display Size", default=0.1, min=0.005, max=100.0,
        description="Viewport display size of the Empty (object scale stays 1, 1, 1)",
    )
    in_front: BoolProperty(
        name="In Front", default=True,
        description="Display helper dummies in front of the mesh in the viewport",
    )
    replace_existing: BoolProperty(
        name="Replace Existing", default=True,
        description="Remove existing branch*_* Empty children before generating new ones",
    )

    def draw(self, context):
        layout = self.layout

        layout.prop(self, 'mode')
        if self.mode != 'WHOLE':
            layout.prop(self, 'island_mode', text="Leaf")
        layout.prop(self, 'axis_mode', text="Direction")
        layout.prop(self, 'root_mode', text="Root")

        box = layout.box()
        box.label(text="Chain")
        col = box.column(align=True)
        col.prop(self, 'points')
        if self.mode != 'WHOLE':
            col.prop(self, 'max_branches')
        if self.mode == 'UNIQUE_UV':
            col.prop(self, 'uv_overlap', slider=True)
        row = col.row(align=True)
        row.prop(self, 'prefix')
        row.prop(self, 'start_index', text="Start")
        col.prop(self, 'base_offset', slider=True)
        col.prop(self, 'tip_offset', slider=True)

        box = layout.box()
        box.label(text="Display")
        col = box.column(align=True)
        col.prop(self, 'display_type')
        col.prop(self, 'auto_size')
        sub = col.column(align=True)
        sub.enabled = not self.auto_size
        sub.prop(self, 'display_size')
        col.prop(self, 'in_front')
        col.prop(self, 'replace_existing')

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data

        if len(mesh.polygons) == 0:
            self.report({'ERROR'}, "Mesh has no faces")
            return {'CANCELLED'}

        co, loop_vert, poly_start, poly_total, uvs = _gather_mesh_arrays(mesh)
        prefix = self.prefix.strip() or "branch"

        if self.replace_existing:
            for child in _find_branch_dummies(obj, prefix):
                bpy.data.objects.remove(child, do_unlink=True)

        island_mode = self.island_mode
        if uvs is None and island_mode == 'UV':
            island_mode = 'MESH'
            self.report({'INFO'}, "No UV map: using mesh islands")

        params = TouchBendingParams(
            mode=self.mode,
            island_mode=island_mode,
            axis_mode=self.axis_mode,
            root=_resolve_root_point(self.root_mode, context, obj, co),
            points=self.points,
            max_branches=self.max_branches,
            uv_overlap=self.uv_overlap,
            base_offset=self.base_offset,
            tip_offset=self.tip_offset,
        )
        result = compute_touch_bending_dummies(
            co, loop_vert, poly_start, poly_total, uvs, params)
        branches = result['branches']

        disp_size = _compute_empty_display_size(co, self.auto_size, self.display_size)
        created = _spawn_branch_dummies(
            context, obj, branches, prefix, self.start_index,
            self.display_type, disp_size, self.in_front,
        )

        if context.area:
            context.area.tag_redraw()

        self.report(
            {'INFO'},
            "Created {0} vertex-snapped dummies ({1} branch(es) from {2} UV group(s))".format(
                created, len(branches), result['uv_groups']
            ),
        )
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_CryTouchBendingProxy(bpy.types.Operator):
    """Create a no-collide Touch Bending trigger proxy (tb_proxy) parented to the active mesh"""
    bl_idname = 'vertexcolormaster.cry_touch_bending_proxy'
    bl_label = 'VCM CryEngine Touch Bending Proxy'
    bl_options = {'REGISTER', 'UNDO'}

    proxy_shape: EnumProperty(name="Shape", items=tb_proxy_shape_items, default='BOX')
    coverage: FloatProperty(
        name="Coverage", default=0.85, min=0.2, max=1.2, subtype='FACTOR',
        description="Fraction of the bush bounding box covered by tb_proxy (slightly smaller than the bush is recommended)",
    )
    z_offset: FloatProperty(
        name="Z Offset", default=0.0, min=-0.5, max=0.5, subtype='FACTOR',
        description="Vertical shift relative to the bush height",
    )
    proxy_name: StringProperty(
        name="Name", default="tb_proxy",
        description="Object and material name for the Touch Bending trigger proxy",
    )
    replace_existing: BoolProperty(
        name="Replace Existing", default=True,
        description="Replace existing tb_proxy child mesh if present",
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        n_verts = len(mesh.vertices)
        if n_verts == 0:
            self.report({'ERROR'}, "Mesh has no vertices")
            return {'CANCELLED'}

        co = np.empty(n_verts * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(n_verts, 3)

        mn = co.min(axis=0)
        mx = co.max(axis=0)
        center = (mn + mx) * 0.5
        ext = np.maximum(mx - mn, 1e-4) * self.coverage
        center[2] += float(mx[2] - mn[2]) * self.z_offset

        proxy_name = self.proxy_name.strip() or "tb_proxy"
        if self.replace_existing:
            for child in _find_tb_proxy_objects(obj, proxy_name):
                data = child.data
                bpy.data.objects.remove(child, do_unlink=True)
                if data is not None and data.users == 0:
                    bpy.data.meshes.remove(data)

        bm = bmesh.new()
        if self.proxy_shape == 'CYLINDER':
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=8,
                radius1=0.5, radius2=0.5, depth=1.0,
            )
        elif self.proxy_shape == 'ICOSPHERE':
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
        else:
            bmesh.ops.create_cube(bm, size=1.0)

        for v in bm.verts:
            v.co.x = v.co.x * float(ext[0]) + float(center[0])
            v.co.y = v.co.y * float(ext[1]) + float(center[1])
            v.co.z = v.co.z * float(ext[2]) + float(center[2])

        proxy_mesh = bpy.data.meshes.new(proxy_name)
        bm.to_mesh(proxy_mesh)
        bm.free()

        mat = bpy.data.materials.get("tb_proxy")
        if mat is None:
            mat = bpy.data.materials.new("tb_proxy")
        mat.diffuse_color = (1.0, 0.0, 0.0, 0.25)
        if getattr(mat, "use_nodes", False) and mat.node_tree:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                if "Base Color" in bsdf.inputs:
                    bsdf.inputs["Base Color"].default_value = (1.0, 0.0, 0.0, 1.0)
                if "Alpha" in bsdf.inputs:
                    bsdf.inputs["Alpha"].default_value = 0.25
        proxy_mesh.materials.append(mat)

        proxy_obj = bpy.data.objects.new(proxy_name, proxy_mesh)
        proxy_obj.parent = obj
        proxy_obj.matrix_parent_inverse.identity()
        proxy_obj.location = (0.0, 0.0, 0.0)
        proxy_obj.rotation_euler = (0.0, 0.0, 0.0)
        proxy_obj.scale = (1.0, 1.0, 1.0)
        proxy_obj.show_transparent = True

        collections = list(obj.users_collection) or [context.scene.collection]
        for coll in collections:
            coll.objects.link(proxy_obj)

        if context.area:
            context.area.tag_redraw()

        self.report({'INFO'}, "Created Touch Bending proxy '{0}'".format(proxy_obj.name))
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_CryTouchBendingClearProxy(bpy.types.Operator):
    """Remove Touch Bending trigger proxy (tb_proxy) child mesh from the active mesh"""
    bl_idname = 'vertexcolormaster.cry_touch_bending_clear_proxy'
    bl_label = 'VCM Clear Touch Bending Proxy'
    bl_options = {'REGISTER', 'UNDO'}

    proxy_name: StringProperty(
        name="Name", default="tb_proxy",
        description="Proxy child mesh name to remove",
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.mode in {'VERTEX_PAINT', 'OBJECT'})

    def execute(self, context):
        obj = context.active_object
        proxy_name = self.proxy_name.strip() or "tb_proxy"
        targets = _find_tb_proxy_objects(obj, proxy_name)
        for child in targets:
            data = child.data
            bpy.data.objects.remove(child, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)
        if context.area:
            context.area.tag_redraw()
        self.report({'INFO'}, "Removed {0} proxy mesh(es)".format(len(targets)))
        return {'FINISHED'}
