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

import bpy
import math
import bmesh
import random
from math import fmod
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from mathutils import Color, Vector, Matrix
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras import view3d_utils

from .vcm_globals import *
from .vcm_helpers import *
import numpy as np
from .vcm_meshdata import (
    selected_face_mask,
    mesh_face_islands,
    island_loop_indices,
    mesh_arrays,
    edge_vertices,
    paint_vertex_mask,
    read_corner_colors,
    write_corner_colors,
    smooth_vertex_values,
    vertex_ambient_occlusion,
    selection_gradient_values,
    rasterize_uv_triangles,
    dilate,
)


def get_builtin_shader(shader_name):
    """Lazy-load GPU shaders at runtime (prevents background/headless import crash in Blender 4.x/5.3)."""
    if bpy.app.version >= (4, 0, 0):
        mapping = {
            '2D_SMOOTH_COLOR': 'SMOOTH_COLOR',
            '2D_UNIFORM_COLOR': 'UNIFORM_COLOR',
        }
        shader_name = mapping.get(shader_name, shader_name)
    return gpu.shader.from_builtin(shader_name)


def draw_gradient_callback(self, context, line_params, line_shader, circle_shader):
    line_batch = batch_for_shader(line_shader, 'LINES', {
        "pos": line_params["coords"],
        "color": line_params["colors"],
    })
    line_shader.bind()
    line_batch.draw(line_shader)

    if circle_shader is not None:
        a = line_params["coords"][0]
        b = line_params["coords"][1]
        radius = (b - a).length
        steps = 50
        circle_points = []
        for i in range(steps + 1):
            angle = (2.0 * math.pi * i) / steps
            point = Vector((a.x + radius * math.cos(angle), a.y + radius * math.sin(angle)))
            circle_points.append(point)

        circle_batch = batch_for_shader(circle_shader, 'LINE_LOOP', {
            "pos": circle_points,
        })
        circle_shader.bind()
        circle_shader.uniform_float("color", line_params["colors"][1])
        circle_batch.draw(circle_shader)


class VERTEXCOLORMASTER_OT_Gradient(bpy.types.Operator):
    """Draw a line with the mouse to paint a vertex color gradient"""
    bl_idname = "vertexcolormaster.gradient"
    bl_label = "VCM Gradient Tool"
    bl_description = "Paint vertex color gradient."
    bl_options = {"REGISTER", "UNDO"}

    _handle = None
    _line_shader = None
    _circle_shader = None

    start_color: FloatVectorProperty(
        name="Start Color",
        subtype='COLOR',
        default=[1.0, 0.0, 0.0],
        description="Start color of the gradient."
    )

    end_color: FloatVectorProperty(
        name="End Color",
        subtype='COLOR',
        default=[0.0, 1.0, 0.0],
        description="End color of the gradient."
    )

    circular_gradient: BoolProperty(
        name="Circular Gradient",
        description="Paint a circular gradient",
        default=False
    )

    use_hue_blend: BoolProperty(
        name="Use Hue Blend",
        description="Gradually blend start and end colors using full hue range instead of simple blend",
        default=False
    )

    # Stored with the operator so the Redo panel can recompute the gradient
    # without the mouse or the 3D view region (the Redo panel runs in its own region).
    start_point: FloatVectorProperty(size=2, options={'HIDDEN', 'SKIP_SAVE'})
    end_point: FloatVectorProperty(size=2, options={'HIDDEN', 'SKIP_SAVE'})
    region_size: FloatVectorProperty(size=2, options={'HIDDEN', 'SKIP_SAVE'})
    view_matrix: FloatVectorProperty(size=16, options={'HIDDEN', 'SKIP_SAVE'})
    has_line: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def store_view(self, context):
        region = context.region
        rv3d = context.region_data
        m = rv3d.perspective_matrix
        self.view_matrix = [m[i][j] for i in range(4) for j in range(4)]
        self.region_size = (region.width, region.height)

    def project(self, co_world, persmat, half_w, half_h):
        """Same math as view3d_utils.location_3d_to_region_2d, with stored view data."""
        prj = persmat @ Vector((co_world[0], co_world[1], co_world[2], 1.0))
        if prj.w <= 0.0:
            return None
        return Vector((half_w + half_w * (prj.x / prj.w), half_h + half_h * (prj.y / prj.w)))

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def paintVerts(self, context, start_point, end_point, start_color, end_color, circular_gradient=False, use_hue_blend=False):
        vm = self.view_matrix
        persmat = Matrix((vm[0:4], vm[4:8], vm[8:12], vm[12:16]))
        half_w = self.region_size[0] * 0.5
        half_h = self.region_size[1] * 0.5

        obj = context.active_object
        mesh = obj.data

        active_attr = get_active_color_attribute(mesh)
        if active_attr is None:
            active_attr = create_color_attribute(mesh, name="Attribute")
        active_attr = ensure_corner_domain_for_paint(mesh, active_attr)
        target_name = active_attr.name

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()

        vertex_data = []
        if mesh.use_paint_mask_vertex:
            for v in bm.verts:
                if v.select:
                    co_2d = self.project(obj.matrix_world @ v.co, persmat, half_w, half_h)
                    if co_2d is not None:
                        vertex_data.append((v, co_2d))
        else:
            for v in bm.verts:
                co_2d = self.project(obj.matrix_world @ v.co, persmat, half_w, half_h)
                if co_2d is not None:
                    vertex_data.append((v, co_2d))

        down_vector = Vector((0, -1, 0))
        direction_vector = Vector((end_point.x - start_point.x, end_point.y - start_point.y, 0))
        if direction_vector.length == 0:
            bm.free()
            return
        direction_vector.normalize()
        rotation = direction_vector.rotation_difference(down_vector)

        translation_matrix = Matrix.Translation(Vector((-start_point.x, -start_point.y, 0)))
        inverse_translation_matrix = translation_matrix.inverted()
        rotation_matrix = rotation.to_matrix().to_4x4()
        combinedMat = inverse_translation_matrix @ rotation_matrix @ translation_matrix

        transStart = combinedMat @ start_point.to_4d()
        transEnd = combinedMat @ end_point.to_4d()
        minY = transStart.y
        maxY = transEnd.y
        heightTrans = maxY - minY
        if heightTrans == 0:
            heightTrans = 1e-6

        transVector = transEnd - transStart
        transLen = transVector.length if transVector.length > 0 else 1e-6

        if use_hue_blend:
            c1 = Color(start_color[:3])
            c2 = Color(end_color[:3])
            c1_hue = c1.h
            c2_hue = c2.h
            hue_separation = c2_hue - c1_hue
            if hue_separation > 0.5:
                hue_separation -= 1.0
            elif hue_separation < -0.5:
                hue_separation += 1.0
            c1_sat = c1.s
            sat_separation = c2.s - c1_sat
            c1_val = c1.v
            val_separation = c2.v - c1_val

        color_layer = bm.loops.layers.color.get(target_name) or bm.loops.layers.color.active
        if color_layer is None:
            color_layer = bm.loops.layers.color.new(target_name)

        for vertex, co_2d in vertex_data:
            vertCo4d = Vector((co_2d.x, co_2d.y, 0))
            transVec = combinedMat @ vertCo4d

            if circular_gradient:
                curVector = transVec.to_4d() - transStart
                curLen = curVector.length
                t = max(min(curLen / transLen, 1.0), 0.0)
            else:
                t = max(min((transVec.y - minY) / heightTrans, 1.0), 0.0)

            color = Color((1, 0, 0))
            if use_hue_blend:
                color.h = fmod(1.0 + c1_hue + hue_separation * t, 1.0)
                color.s = c1_sat + sat_separation * t
                color.v = c1_val + val_separation * t
            else:
                color.r = start_color[0] + (end_color[0] - start_color[0]) * t
                color.g = start_color[1] + (end_color[1] - start_color[1]) * t
                color.b = start_color[2] + (end_color[2] - start_color[2]) * t

            if mesh.use_paint_mask:
                face_loops = [loop for loop in vertex.link_loops if loop.face.select]
            else:
                face_loops = [loop for loop in vertex.link_loops]

            for loop in face_loops:
                new_color = loop[color_layer]
                new_color[0] = color.r
                new_color[1] = color.g
                new_color[2] = color.b
                loop[color_layer] = new_color

        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    def axis_snap(self, start, end, delta):
        if start.x - delta < end.x < start.x + delta:
            return Vector((start.x, end.y))
        if start.y - delta < end.y < start.y + delta:
            return Vector((end.x, start.y))
        return end

    def modal(self, context, event):
        context.area.tag_redraw()

        if self._handle is None:
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                brush = get_paint_color_source(context)
                c1 = tuple(brush.color) if brush else (1.0, 0.0, 0.0)
                c2 = tuple(brush.secondary_color) if brush else (0.0, 0.0, 0.0)

                self.start_color = c1
                self.end_color = c2

                if self._line_shader is None:
                    self._line_shader = get_builtin_shader('SMOOTH_COLOR')
                if self._circle_shader is None:
                    self._circle_shader = get_builtin_shader('UNIFORM_COLOR')

                mouse_position = Vector((event.mouse_region_x, event.mouse_region_y))
                self.line_params = {
                    "coords": [mouse_position, mouse_position],
                    "colors": [c1 + (1.0,), c2 + (1.0,)],
                    "width": 1,
                }
                args = (
                    self,
                    context,
                    self.line_params,
                    self._line_shader,
                    (self._circle_shader if self.circular_gradient else None),
                )
                self._handle = bpy.types.SpaceView3D.draw_handler_add(
                    draw_gradient_callback, args, 'WINDOW', 'POST_PIXEL'
                )
        else:
            if event.type in {'MOUSEMOVE', 'LEFTMOUSE'}:
                line_params = self.line_params
                delta = 20

                start_point = line_params["coords"][0]
                end_point = Vector((event.mouse_region_x, event.mouse_region_y))
                if event.shift:
                    end_point = self.axis_snap(start_point, end_point, delta)
                line_params["coords"] = [start_point, end_point]

                if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and end_point != start_point:
                    bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
                    self._handle = None

                    self.start_point = (start_point.x, start_point.y)
                    self.end_point = (end_point.x, end_point.y)
                    self.store_view(context)
                    self.has_line = True
                    return self.execute(context)

        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return {'PASS_THROUGH'}

        if event.type in {'RIGHTMOUSE', 'ESC'}:
            if self._handle is not None:
                bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
                self._handle = None
            return {'CANCELLED'}

        return {'RUNNING_MODAL'}

    def execute(self, context):
        if not self.has_line:
            return {'CANCELLED'}
        start_point = Vector(self.start_point).to_3d()
        end_point = Vector(self.end_point).to_3d()
        start_color = list(self.start_color)
        end_color = list(self.end_color)

        active_attr = get_active_color_attribute(context.active_object.data)
        isolate = get_isolated_channel_ids(active_attr)
        use_hue_blend = self.use_hue_blend
        if isolate is not None:
            start_color = [rgb_to_luminosity(start_color)] * 3
            end_color = [rgb_to_luminosity(end_color)] * 3
            use_hue_blend = False

        self.paintVerts(
            context,
            start_point,
            end_point,
            start_color,
            end_color,
            self.circular_gradient,
            use_hue_blend,
        )
        return {'FINISHED'}

    def invoke(self, context, event):
        if context.area and context.area.type == 'VIEW_3D':
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        self.report({'WARNING'}, "View3D not found, cannot run operator")
        return {'CANCELLED'}


class VERTEXCOLORMASTER_OT_RandomizeMeshIslandColors(bpy.types.Operator):
    """Assign random colors to separate mesh islands"""
    bl_idname = 'vertexcolormaster.randomize_mesh_island_colors'
    bl_label = 'VCM Randomize Island Colors'
    bl_options = {'REGISTER', 'UNDO'}

    random_seed: IntProperty(
        name="Random Seed",
        description="Seed for the randomization. Change this value to get different random colors.",
        default=1,
        min=1,
        max=1000
    )

    randomize_hue: BoolProperty(name="Randomize Hue", default=True)
    randomize_saturation: BoolProperty(name="Randomize Saturation", default=False)
    randomize_value: BoolProperty(name="Randomize Value", default=False)

    base_hue: FloatProperty(name="Hue", default=0.0, min=0.0, max=1.0)
    base_saturation: FloatProperty(name="Saturation", default=1.0, min=0.0, max=1.0)
    base_value: FloatProperty(name="Value", default=1.0, min=0.0, max=1.0)

    order_based: BoolProperty(
        name="Order Based",
        description="Colors assigned based on island index for maximum color separation.",
        default=False
    )

    merge_similar: BoolProperty(
        name="Merge Similar",
        description="Use the same color for similar parts of the mesh (determined by equal face count).",
        default=False
    )

    def draw(self, context):
        layout = self.layout
        layout.label(text="Randomization Parameters")

        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(self, 'randomize_hue', text="Randomize")
        row.prop(self, 'base_hue', text="H", slider=True)
        row = col.row(align=True)
        row.prop(self, 'randomize_saturation', text="Randomize")
        row.prop(self, 'base_saturation', text="S", slider=True)
        row = col.row(align=True)
        row.prop(self, 'randomize_value', text="Randomize")
        row.prop(self, 'base_value', text="V", slider=True)

        col = layout.column(align=True)
        col.prop(self, 'merge_similar')
        row = col.row()
        row.prop(self, 'order_based')
        row.enabled = not self.merge_similar
        col.prop(self, 'random_seed', text="Seed")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        mesh = context.active_object.data
        random.seed(self.random_seed)

        active_attr = get_active_color_attribute(mesh)
        if active_attr is None:
            active_attr = create_color_attribute(mesh, name="Attribute")
        active_attr = ensure_corner_domain_for_paint(mesh, active_attr)
        isolate = get_isolated_channel_ids(active_attr)

        # Direct mesh data access: no Edit Mode round trip, so the Redo panel works.
        mesh_islands, poly_start, poly_total = mesh_face_islands(mesh, selected_face_mask(mesh))
        colors, prop = read_corner_colors(active_attr, len(mesh.loops))

        island_colors = {}
        separationDiff = 1.0 if len(mesh_islands) == 0 else 1.0 / len(mesh_islands)

        for index, island in enumerate(mesh_islands):
            color = Color((1, 0, 0))

            if self.merge_similar:
                face_count = len(island)
                if face_count in island_colors:
                    color = island_colors[face_count]
                else:
                    if isolate is not None:
                        v = random.random()
                        color = Color((v, v, v))
                    else:
                        color.h = random.random() if self.randomize_hue else self.base_hue
                        color.s = random.random() if self.randomize_saturation else self.base_saturation
                        color.v = random.random() if self.randomize_value else self.base_value
                    island_colors[face_count] = color
            else:
                if isolate is not None:
                    v = index * separationDiff if self.order_based else random.random()
                    color = Color((v, v, v))
                else:
                    if self.order_based:
                        color.h = index * separationDiff if self.randomize_hue else self.base_hue
                        color.s = index * separationDiff if self.randomize_saturation else self.base_saturation
                        color.v = index * separationDiff if self.randomize_value else self.base_value
                    else:
                        color.h = random.random() if self.randomize_hue else self.base_hue
                        color.s = random.random() if self.randomize_saturation else self.base_saturation
                        color.v = random.random() if self.randomize_value else self.base_value

            L = island_loop_indices(island, poly_start, poly_total)
            colors[L, 0] = color.r
            colors[L, 1] = color.g
            colors[L, 2] = color.b

        write_corner_colors(mesh, active_attr, colors, prop)

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_RandomizeMeshIslandColorsPerChannel(bpy.types.Operator):
    """Assign random values per active channel to separate mesh islands"""
    bl_idname = 'vertexcolormaster.randomize_mesh_island_colors_per_channel'
    bl_label = 'VCM Randomize Island Colors Per Channel'
    bl_options = {'REGISTER', 'UNDO'}

    active_channels: EnumProperty(
        name="Active Channels",
        options={'ENUM_FLAG'},
        items=channel_items,
        description="Which channels to enable.",
        default={'R', 'G', 'B'},
    )

    random_seed: IntProperty(
        name="Random Seed",
        default=1,
        min=1,
        max=1000
    )

    merge_similar: BoolProperty(
        name="Merge Similar",
        default=False
    )

    value_min: FloatProperty(name="Min", default=0.0, min=0.0, max=1.0)
    value_max: FloatProperty(name="Max", default=1.0, min=0.0, max=1.0)

    def draw(self, context):
        layout = self.layout
        layout.label(text="Affected Channels")

        col = layout.column()
        row = col.row(align=True)
        row.prop(self, 'active_channels')

        layout.label(text="Randomization Parameters")
        layout.prop(self, 'merge_similar')
        layout.prop(self, 'random_seed', text="Seed")
        layout.prop(self, 'value_min', text="Min", slider=True)
        layout.prop(self, 'value_max', text="Max", slider=True)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def invoke(self, context, event):
        settings = context.scene.vertex_color_master_settings
        self.active_channels = settings.active_channels
        return self.execute(context)

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        active_attr = get_active_color_attribute(mesh)
        isolate = get_isolated_channel_ids(active_attr)
        if isolate is not None:
            self.report({'ERROR'}, "Randomise Islands Per Channel does not work in isolate mode")
            return {'CANCELLED'}

        rgba_mask = get_active_channel_mask(self.active_channels)
        random.seed(self.random_seed)
        set_island_colors_per_channel(mesh, rgba_mask, self.merge_similar, self.value_min, self.value_max)

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_BlurChannel(bpy.types.Operator):
    """Blur values of a particular channel"""
    bl_idname = 'vertexcolormaster.blur_channel'
    bl_label = 'VCM Blur Channel'
    bl_options = {'REGISTER', 'UNDO'}

    factor: FloatProperty(name="Factor", default=0.5, min=0.0, max=1.0)
    iterations: IntProperty(name="Iterations", default=1, min=1, max=200)
    expand: FloatProperty(name="Expand/Contract", default=0.0, min=-1.0, max=1.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        isolate = get_isolated_channel_ids(vcol)

        if isolate is None:
            self.report({'ERROR'}, "Blur only works with an isolated channel")
            return {'CANCELLED'}

        # Smooth the channel directly on vertex values (same math as Blender's
        # 'Smooth Vertex Weights'); no Weight Paint round trip, no temp vertex group,
        # so the Redo panel works.
        vcol = ensure_corner_domain_for_paint(mesh, vcol)
        channel_idx = channel_id_to_idx(isolate[1])
        loop_vert, _le, _lp, _ps, _pt = mesh_arrays(mesh)
        n_verts = len(mesh.vertices)
        colors, prop = read_corner_colors(vcol, len(mesh.loops))

        # per-vertex value = average of its face corners (as color_to_weights did)
        acc = np.bincount(loop_vert, weights=colors[:, channel_idx], minlength=n_verts)
        cnt = np.bincount(loop_vert, minlength=n_verts)
        values = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)

        values = smooth_vertex_values(
            values, edge_vertices(mesh),
            factor=self.factor, iterations=self.iterations, expand=self.expand,
            vert_mask=paint_vertex_mask(mesh),
        )

        # write back to all RGB channels of the isolated layer (as weights_to_color did)
        v = values[loop_vert]
        colors[:, 0] = v
        colors[:, 1] = v
        colors[:, 2] = v
        write_corner_colors(mesh, vcol, colors, prop)

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_ColorToUVs(bpy.types.Operator):
    """Copy vertex color channel to UVs"""
    bl_idname = 'vertexcolormaster.color_to_uvs'
    bl_label = 'VCM Color to UVs'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        color_to_uvs(context.active_object.data, vi['src_vcol'], vi['dst_uv'], 0, 1)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_UVsToColor(bpy.types.Operator):
    """Copy UVs to vertex color channel"""
    bl_idname = 'vertexcolormaster.uvs_to_color'
    bl_label = 'VCM UVs to Color'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        uvs_to_color(context.active_object.data, vi['src_uv'], vi['dst_vcol'], 0, 1)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_NormalsToColor(bpy.types.Operator):
    """Copy Custom Normals to vertex color channel"""
    bl_idname = 'vertexcolormaster.normals_to_color'
    bl_label = 'VCM Normals to Color'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=False, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        obj = context.active_object
        normals = get_custom_normals(obj)
        normals_to_color(obj.data, normals, vi['dst_vcol'])
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_ColorToNormals(bpy.types.Operator):
    """Copy vertex color channel to custom normals"""
    bl_idname = 'vertexcolormaster.color_to_normals'
    bl_label = 'VCM Color to Normals'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=False)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        color_to_normals(context.active_object.data, vi['src_vcol'])
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_ColorToWeights(bpy.types.Operator):
    """Copy vertex color channel to vertex group weights"""
    bl_idname = 'vertexcolormaster.color_to_weights'
    bl_label = 'VCM Color to Weights'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        color_to_weights(context.active_object, vi['src_vcol'], vi['src_channel_idx'], vi['dst_vgroup_idx'])
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_WeightsToColor(bpy.types.Operator):
    """Copy vertex group weights to vertex color channel"""
    bl_idname = 'vertexcolormaster.weights_to_color'
    bl_label = 'VCM Weights to color'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        weights_to_color(
            context.active_object.data,
            vi['src_vgroup_idx'],
            vi['dst_vcol'],
            vi['dst_channel_idx']
        )
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_RgbToGrayscale(bpy.types.Operator):
    """Convert the RGB color of a vertex color layer to a grayscale value"""
    bl_idname = 'vertexcolormaster.rgb_to_grayscale'
    bl_label = 'VCM RGB to grayscale'
    bl_options = {'REGISTER', 'UNDO'}

    all_channels: BoolProperty(
        name="All Channels",
        default=True,
        description="Put the grayscale value into all channels of the destination."
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        convert_rgb_to_luminosity(
            context.active_object.data,
            vi['src_vcol'],
            vi['dst_vcol'],
            vi['dst_channel_idx'],
            self.all_channels
        )
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_CopyChannel(bpy.types.Operator):
    """Copy or swap channel data from one channel to another"""
    bl_idname = 'vertexcolormaster.copy_channel'
    bl_label = 'VCM Copy channel data'
    bl_options = {'REGISTER', 'UNDO'}

    swap_channels: BoolProperty(name="Swap Channels", default=False)
    all_channels: BoolProperty(name="All Channels", default=False)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        copy_channel(
            context.active_object.data,
            vi['src_vcol'],
            vi['dst_vcol'],
            vi['src_channel_idx'],
            vi['dst_channel_idx'],
            self.swap_channels,
            self.all_channels
        )
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_BlendChannels(bpy.types.Operator):
    """Blend source and destination channels (result is saved in destination)"""
    bl_idname = 'vertexcolormaster.blend_channels'
    bl_label = 'VCM Blend Channels'
    bl_options = {'REGISTER', 'UNDO'}

    blend_mode: EnumProperty(
        name="Blend Mode",
        items=channel_blend_mode_items,
        default='ADD'
    )

    result_channel_id: EnumProperty(
        name="Result Channel",
        items=channel_items,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def invoke(self, context, event):
        settings = context.scene.vertex_color_master_settings
        self.result_channel_id = settings.dst_channel_id
        return self.execute(context)

    def execute(self, context):
        vi = get_validated_input(context, get_src=True, get_dst=True)
        if vi['error'] is not None:
            self.report({'ERROR'}, vi['error'])
            return {'CANCELLED'}

        result_channel_idx = channel_id_to_idx(self.result_channel_id)
        blend_channels(
            context.active_object.data,
            vi['src_vcol'],
            vi['dst_vcol'],
            vi['src_channel_idx'],
            vi['dst_channel_idx'],
            result_channel_idx,
            self.blend_mode
        )
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_Fill(bpy.types.Operator):
    """Fill the active vertex color channel(s)"""
    bl_idname = 'vertexcolormaster.fill'
    bl_label = 'VCM Fill'
    bl_options = {'REGISTER', 'UNDO'}

    value: FloatProperty(name="Value", default=1.0, min=0.0, max=1.0)
    fill_with_color: BoolProperty(name="Fill with Color", default=False)
    fill_color: FloatVectorProperty(name="Fill Color", subtype='COLOR', default=[1.0, 1.0, 1.0])

    active_channels: EnumProperty(
        name="Channels",
        items=channel_items,
        description="Channels to affect (taken from the panel's Active Channels when the tool runs)",
        default={'R', 'G', 'B'},
        # SKIP_SAVE: never reuse the channels of a previous run, always start from the panel
        options={'ENUM_FLAG', 'SKIP_SAVE'},
    )

    def resolve_channels(self, context, isolate_mode):
        """
        First run: copy the panel's Active Channels into this operator, so the Redo panel
        replays (and can change) exactly the channels that were used.
        """
        if isolate_mode:
            return {'R', 'G', 'B'}
        if not self.properties.is_property_set("active_channels"):
            self.active_channels = context.scene.vertex_color_master_settings.active_channels
        return self.active_channels

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.vertex_color_master_settings
        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")

        isolate_mode = get_isolated_channel_ids(vcol) is not None

        active_channels = self.resolve_channels(context, isolate_mode)
        if self.fill_with_color or isolate_mode:
            color = [self.value] * 4 if isolate_mode else list(self.fill_color) + [1.0]
            fill_selected(mesh, vcol, color, ['R', 'G', 'B'])
        else:
            color = [self.value] * 4
            fill_selected(mesh, vcol, color, active_channels)

        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'value', slider=True)
        layout.prop(self, 'fill_with_color')
        if self.fill_with_color:
            layout.prop(self, 'fill_color', text="")
        else:
            row = layout.row(align=True)
            row.prop(self, 'active_channels', expand=True)


class VERTEXCOLORMASTER_OT_Invert(bpy.types.Operator):
    """Invert active vertex color channel(s)"""
    bl_idname = 'vertexcolormaster.invert'
    bl_label = 'VCM Invert'
    bl_options = {'REGISTER', 'UNDO'}

    active_channels: EnumProperty(
        name="Channels",
        items=channel_items,
        description="Channels to affect (taken from the panel's Active Channels when the tool runs)",
        default={'R', 'G', 'B'},
        # SKIP_SAVE: never reuse the channels of a previous run, always start from the panel
        options={'ENUM_FLAG', 'SKIP_SAVE'},
    )

    def resolve_channels(self, context, isolate_mode):
        """
        First run: copy the panel's Active Channels into this operator, so the Redo panel
        replays (and can change) exactly the channels that were used.
        """
        if isolate_mode:
            return {'R', 'G', 'B'}
        if not self.properties.is_property_set("active_channels"):
            self.active_channels = context.scene.vertex_color_master_settings.active_channels
        return self.active_channels

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.vertex_color_master_settings
        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        active_channels = self.resolve_channels(context, get_isolated_channel_ids(vcol) is not None)

        invert_selected(mesh, vcol, active_channels)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_Posterize(bpy.types.Operator):
    """Posterize active vertex color channel(s)"""
    bl_idname = 'vertexcolormaster.posterize'
    bl_label = 'VCM Posterize'
    bl_options = {'REGISTER', 'UNDO'}

    steps: IntProperty(name="Steps", default=2, min=2, max=256)

    active_channels: EnumProperty(
        name="Channels",
        items=channel_items,
        description="Channels to affect (taken from the panel's Active Channels when the tool runs)",
        default={'R', 'G', 'B'},
        # SKIP_SAVE: never reuse the channels of a previous run, always start from the panel
        options={'ENUM_FLAG', 'SKIP_SAVE'},
    )

    def resolve_channels(self, context, isolate_mode):
        """
        First run: copy the panel's Active Channels into this operator, so the Redo panel
        replays (and can change) exactly the channels that were used.
        """
        if isolate_mode:
            return {'R', 'G', 'B'}
        if not self.properties.is_property_set("active_channels"):
            self.active_channels = context.scene.vertex_color_master_settings.active_channels
        return self.active_channels

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.vertex_color_master_settings
        steps = self.steps - 1

        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        active_channels = self.resolve_channels(context, get_isolated_channel_ids(vcol) is not None)

        posterize_selected(mesh, vcol, steps, active_channels)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_Remap(bpy.types.Operator):
    """Remap active vertex color channel(s)"""
    bl_idname = 'vertexcolormaster.remap'
    bl_label = 'VCM Remap'
    bl_options = {'REGISTER', 'UNDO'}

    active_channels: EnumProperty(
        name="Active Channels",
        options={'ENUM_FLAG'},
        items=channel_items,
        default={'R', 'G', 'B'},
    )

    min0: FloatProperty(default=0.0, min=0.0, max=1.0)
    max0: FloatProperty(default=1.0, min=0.0, max=1.0)
    min1: FloatProperty(default=0.0, min=0.0, max=1.0)
    max1: FloatProperty(default=1.0, min=0.0, max=1.0)
    isolate_mode: BoolProperty(default=False)

    def draw(self, context):
        layout = self.layout
        if not self.isolate_mode:
            col = layout.column()
            row = col.row(align=True)
            row.prop(self, 'active_channels')

        layout.label(text="Input Range")
        layout.prop(self, 'min0', text="Min", slider=True)
        layout.prop(self, 'max0', text="Max", slider=True)

        layout.label(text="Output Range")
        layout.prop(self, 'min1', text="Min", slider=True)
        layout.prop(self, 'max1', text="Max", slider=True)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def invoke(self, context, event):
        settings = context.scene.vertex_color_master_settings
        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        self.isolate_mode = get_isolated_channel_ids(vcol) is not None
        self.active_channels = settings.active_channels if not self.isolate_mode else {'R', 'G', 'B'}
        return self.execute(context)

    def execute(self, context):
        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        remap_selected(mesh, vcol, self.min0, self.max0, self.min1, self.max1, self.active_channels)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_EditBrushSettings(bpy.types.Operator):
    """Set vertex paint brush settings (Blender 4.3+ / 5.3 Brush Asset System compatible)"""
    bl_idname = 'vertexcolormaster.edit_brush_settings'
    bl_label = 'VCM Edit Brush Settings'
    bl_options = {'REGISTER', 'UNDO'}

    blend_mode: EnumProperty(
        name='Blend Mode',
        default='MIX',
        items=brush_blend_mode_items,
        description="Blending method to use when painting with the brush."
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        vp = getattr(context.tool_settings, "vertex_paint", None)
        if vp is None:
            return {'CANCELLED'}

        prev_src = get_paint_color_source(context)
        c1 = tuple(prev_src.color) if prev_src else (1.0, 1.0, 1.0)
        c2 = tuple(prev_src.secondary_color) if prev_src else (0.0, 0.0, 0.0)

        # Blender 4.3+: brushes are assets and Paint.brush is read-only.
        # Only switch brushes when the brush type has to change (Draw <-> Blur);
        # Mix / Add / Sub on a paint brush just change its blend mode.
        want = 'BLUR' if self.blend_mode == 'BLUR' else 'DRAW'
        if vertex_brush_type(vp.brush) != want:
            if not activate_vertex_brush(context, want):
                self.report(
                    {'WARNING'},
                    "No {0} brush found for Vertex Paint. Select one in the brush asset shelf.".format(
                        "Blur" if want == 'BLUR' else "Paint")
                )
                return {'CANCELLED'}

        active_brush = vp.brush
        if want == 'DRAW' and active_brush is not None and hasattr(active_brush, "blend"):
            try:
                active_brush.blend = self.blend_mode
            except Exception as ex:
                self.report({'WARNING'}, "Could not set blend mode: {0}".format(ex))

        src = get_paint_color_source(context)
        if src:
            src.color = c1
            src.secondary_color = c2

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_QuickFill(bpy.types.Operator):
    """Quick fill vertex color RGB with current brush color. Can use selection mask"""
    bl_idname = 'vertexcolormaster.quick_fill'
    bl_label = 'VCM Fill Color'
    bl_options = {'REGISTER', 'UNDO'}

    fill_color: FloatVectorProperty(
        name="Fill Color",
        subtype='COLOR',
        default=[1.0, 1.0, 1.0],
        description="Color to fill vertex color data with."
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        mesh = context.active_object.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")

        quick_fill_selected(mesh, vcol, self.fill_color)
        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_IsolateChannel(bpy.types.Operator):
    """Isolate a specific channel to paint in grayscale"""
    bl_idname = 'vertexcolormaster.isolate_channel'
    bl_label = 'VCM Isolate Channel'
    bl_options = {'REGISTER', 'UNDO'}

    src_channel_id: EnumProperty(
        name="Source Channel",
        items=channel_items,
        description="Source (Src) color channel."
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        settings = context.scene.vertex_color_master_settings
        obj = context.active_object
        mesh = obj.data
        attrs = get_color_attributes(mesh)

        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            self.report({'ERROR'}, "Mesh has no color attribute to isolate.")
            return {'CANCELLED'}

        iso_vcol_id = "{0}_{1}_{2}".format(isolate_mode_name_prefix, self.src_channel_id, vcol.name)
        if attrs and iso_vcol_id in attrs:
            error = "{0} Channel has already been isolated to {1}. Apply or Discard before isolating again.".format(
                self.src_channel_id, iso_vcol_id
            )
            self.report({'ERROR'}, error)
            return {'CANCELLED'}

        # clear any colors left saved from an isolate that ended without Apply / Discard
        isolate_brush_sync(context)

        iso_vcol = create_color_attribute(mesh, name=iso_vcol_id, domain='CORNER', data_type='BYTE_COLOR')
        channel_idx = channel_id_to_idx(self.src_channel_id)

        copy_channel(mesh, vcol, iso_vcol, channel_idx, channel_idx, dst_all_channels=True, alpha_mode='FILL')
        set_active_color_attribute(mesh, iso_vcol)

        brush = get_paint_color_source(context)
        if brush:
            # kept for files / tools that still read these scene settings
            settings.brush_color = brush.color
            settings.brush_secondary_color = brush.secondary_color
        isolate_brush_sync(context)

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_ApplyIsolatedChannel(bpy.types.Operator):
    """Apply isolated channel back to the vertex color layer it came from"""
    bl_idname = 'vertexcolormaster.apply_isolated'
    bl_label = "VCM Apply Isolated Channel"
    bl_options = {'REGISTER', 'UNDO'}

    discard: BoolProperty(
        name="Discard Changes",
        default=False,
        description="Discard changes to the isolated channel instead of applying them."
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is not None and obj.type == 'MESH':
            vcol = get_active_color_attribute(obj.data)
            vcol_info = get_isolated_channel_ids(vcol)
            return vcol_info is not None
        return False

    def execute(self, context):
        settings = context.scene.vertex_color_master_settings
        mesh = context.active_object.data
        attrs = get_color_attributes(mesh)

        iso_vcol = get_active_color_attribute(mesh)
        if iso_vcol is None:
            return {'CANCELLED'}

        fallback = (tuple(settings.brush_color), tuple(settings.brush_secondary_color))

        vcol_info = get_isolated_channel_ids(iso_vcol)
        target_name = vcol_info[0]
        channel_idx = channel_id_to_idx(vcol_info[1])

        if self.discard:
            remove_color_attribute(mesh, iso_vcol)
            if attrs and target_name in attrs:
                set_active_color_attribute(mesh, attrs[target_name])
            isolate_brush_sync(context, *fallback)
            return {'FINISHED'}

        if not attrs or target_name not in attrs:
            error = "Mesh has no color attribute named '{0}'. Was it renamed or deleted?".format(target_name)
            self.report({'ERROR'}, error)
            return {'CANCELLED'}

        vcol = attrs[target_name]
        copy_channel(mesh, iso_vcol, vcol, 0, channel_idx)
        set_active_color_attribute(mesh, vcol)
        remove_color_attribute(mesh, iso_vcol)
        isolate_brush_sync(context, *fallback)

        return {'FINISHED'}


class VERTEXCOLORMASTER_OT_FlipBrushColors(bpy.types.Operator):
    """Toggle foreground and background brush colors"""
    bl_idname = 'vertexcolormaster.brush_colors_flip'
    bl_label = "VCM Flip Brush Colors"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == "VERTEX_PAINT"

    def execute(self, context):
        brush = get_paint_color_source(context)
        if brush is None:
            return {'CANCELLED'}

        settings = context.scene.vertex_color_master_settings
        obj = context.active_object
        active_attr = get_active_color_attribute(obj.data) if (obj and obj.type == 'MESH') else None

        if (obj is not None and obj.type == 'MESH' and get_isolated_channel_ids(active_attr) is not None) or settings.use_grayscale:
            v1 = settings.brush_value_isolate
            v2 = settings.brush_secondary_value_isolate
            settings.brush_value_isolate = v2
            settings.brush_secondary_value_isolate = v1
            brush.color = Color((v2, v2, v2))
            brush.secondary_color = Color((v1, v1, v1))
        else:
            color = Color(brush.color)
            brush.color = brush.secondary_color
            brush.secondary_color = color

        return {'FINISHED'}


def _channels_for_write(op, context, isolate_mode):
    """Shared by the new tools: stored channels (Redo safe), RGB while isolated."""
    if isolate_mode:
        return {'R', 'G', 'B'}
    if not op.properties.is_property_set("active_channels"):
        op.active_channels = context.scene.vertex_color_master_settings.active_channels
    return op.active_channels


def _write_vertex_values(mesh, attr, loop_vert, values, channels, loop_mask=None):
    colors, prop = read_corner_colors(attr, len(mesh.loops))
    v = values[loop_vert]
    sel = slice(None) if loop_mask is None else loop_mask
    for cid in channels:
        idx = channel_id_to_idx(cid)
        colors[sel, idx] = v[sel]
    write_corner_colors(mesh, attr, colors, prop)


class VERTEXCOLORMASTER_OT_AmbientOcclusion(bpy.types.Operator):
    """Compute ambient occlusion per vertex and write it to the active channels (RGB, single channels or Alpha).
Works directly on the mesh with ray casts, no render bake"""
    bl_idname = 'vertexcolormaster.ambient_occlusion'
    bl_label = 'VCM Ambient Occlusion'
    bl_options = {'REGISTER', 'UNDO'}

    active_channels: EnumProperty(
        name="Channels",
        items=channel_items,
        description="Channels that receive the AO (taken from the panel's Active Channels when the tool runs; "
                    "ignored in isolate mode)",
        default={'R', 'G', 'B'},
        options={'ENUM_FLAG', 'SKIP_SAVE'},
    )
    samples: IntProperty(name="Samples", default=32, min=4, max=256,
                         description="Rays per vertex side. Higher = smoother but slower")
    distance: FloatProperty(name="Distance", default=0.25, min=0.01, max=2.0,
                            description="Ray length, relative to the object's size")
    two_sided: BoolProperty(name="Two Sided", default=True,
                            description="Test both sides of the surface (thin leaves and cards)")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    gamma: FloatProperty(name="Gamma", default=1.0, min=0.1, max=8.0,
                         description="Higher = darker occlusion")
    smooth: IntProperty(name="Smooth", default=1, min=0, max=20,
                        description="Smoothing iterations over neighbouring vertices")
    seed: IntProperty(name="Seed", default=1, min=0, max=10000)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def execute(self, context):
        from mathutils.bvhtree import BVHTree

        obj = context.active_object
        mesh = obj.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        vcol = ensure_corner_domain_for_paint(mesh, vcol)
        isolate = get_isolated_channel_ids(vcol) is not None

        n_verts = len(mesh.vertices)
        co = np.empty(n_verts * 3)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(n_verts, 3)
        normals = np.empty(n_verts * 3)
        try:
            mesh.vertex_normals.foreach_get('vector', normals)
        except AttributeError:
            mesh.vertices.foreach_get('normal', normals)
        normals = normals.reshape(n_verts, 3)

        mesh.calc_loop_triangles()
        n_tris = len(mesh.loop_triangles)
        tris = np.empty(n_tris * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get('vertices', tris)
        bvh = BVHTree.FromPolygons(co.tolist(), tris.reshape(n_tris, 3).tolist())

        def ray_hit(origin, direction, dist):
            return bvh.ray_cast(Vector(origin), Vector(direction), dist)[0] is not None

        size = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0))) if n_verts else 0.0
        vmask = paint_vertex_mask(mesh)
        ao = vertex_ambient_occlusion(
            co, normals, ray_hit,
            samples=self.samples, distance=self.distance * size,
            two_sided=self.two_sided, seed=self.seed,
            bias=max(size * 1e-5, 1e-6), vert_mask=vmask,
        )
        if self.smooth > 0:
            ao = smooth_vertex_values(ao, edge_vertices(mesh), factor=0.5,
                                      iterations=self.smooth, vert_mask=vmask)
        ao = ao ** self.gamma
        ao = 1.0 - self.strength * (1.0 - ao)

        loop_vert, _le, _lp, _ps, _pt = mesh_arrays(mesh)
        loop_mask = None if vmask is None else vmask[loop_vert]
        channels = _channels_for_write(self, context, isolate)
        if not channels:
            self.report({'WARNING'}, "No channel selected")
            return {'CANCELLED'}
        _write_vertex_values(mesh, vcol, loop_vert, ao, channels, loop_mask)
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.prop(self, 'active_channels', expand=True)
        col = layout.column(align=True)
        col.prop(self, 'samples')
        col.prop(self, 'distance')
        layout.prop(self, 'two_sided')
        col = layout.column(align=True)
        col.prop(self, 'strength', slider=True)
        col.prop(self, 'gamma')
        col.prop(self, 'smooth')
        col.prop(self, 'seed')


class VERTEXCOLORMASTER_OT_SelectionGradient(bpy.types.Operator):
    """Gradient from the selected vertices: 0 at the selection, 1 at the farthest vertex.
Select the start vertices with the vertex (or face) selection mask"""
    bl_idname = 'vertexcolormaster.selection_gradient'
    bl_label = 'VCM Gradient from Selection'
    bl_options = {'REGISTER', 'UNDO'}

    active_channels: EnumProperty(
        name="Channels",
        items=channel_items,
        description="Channels to write (taken from the panel's Active Channels when the tool runs)",
        default={'R', 'G', 'B'},
        options={'ENUM_FLAG', 'SKIP_SAVE'},
    )
    distance_mode: EnumProperty(
        name="Distance",
        items=(
            ('GEODESIC', "Along Surface", "Distance along the mesh edges (follows stems and branches)"),
            ('EUCLIDEAN', "Straight Line", "Straight-line distance"),
        ),
        default='GEODESIC',
    )
    value_min: FloatProperty(name="Start", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                             description="Value at the selection")
    value_max: FloatProperty(name="End", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
                             description="Value at the farthest vertex")
    gamma: FloatProperty(name="Gamma", default=1.0, min=0.1, max=8.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == 'VERTEX_PAINT' and obj.type == 'MESH'

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.prop(self, 'active_channels', expand=True)
        layout.prop(self, 'distance_mode')
        row = layout.row(align=True)
        row.prop(self, 'value_min', slider=True)
        row.prop(self, 'value_max', slider=True)
        layout.prop(self, 'gamma')

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            vcol = create_color_attribute(mesh, name="Attribute")
        vcol = ensure_corner_domain_for_paint(mesh, vcol)
        channels = _channels_for_write(self, context, get_isolated_channel_ids(vcol) is not None)

        n_verts = len(mesh.vertices)
        loop_vert, _le, loop_poly, _ps, _pt = mesh_arrays(mesh)
        if mesh.use_paint_mask:
            fsel = np.empty(len(mesh.polygons), dtype=bool)
            mesh.polygons.foreach_get('select', fsel)
            src = np.zeros(n_verts, dtype=bool)
            src[loop_vert[fsel[loop_poly]]] = True
        else:
            src = np.empty(n_verts, dtype=bool)
            mesh.vertices.foreach_get('select', src)
        sources = np.nonzero(src)[0]
        if len(sources) == 0 or len(sources) == n_verts:
            self.report({'ERROR'}, "Select the start vertices first (vertex or face selection mask)")
            return {'CANCELLED'}

        co = np.empty(n_verts * 3)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(n_verts, 3)
        t = selection_gradient_values(co, edge_vertices(mesh), sources,
                                      mode=self.distance_mode, gamma=self.gamma)
        values = self.value_min + t * (self.value_max - self.value_min)
        _write_vertex_values(mesh, vcol, loop_vert, values, channels)
        return {'FINISHED'}


def _uv_layer_items(self, context):
    obj = context.active_object if context else None
    items = [('__ACTIVE__', "Active UV Map", "")]
    if obj is not None and obj.type == 'MESH':
        items += [(uv.name, uv.name, "") for uv in obj.data.uv_layers]
    return items


class VERTEXCOLORMASTER_OT_BakeToTexture(bpy.types.Operator):
    """Bake vertex colors to images in UV space (per channel grayscale and/or RGBA).
Stored values are copied as they are (255 stays 255), no render bake"""
    bl_idname = 'vertexcolormaster.bake_to_texture'
    bl_label = 'VCM Bake to Texture'
    bl_options = {'REGISTER', 'UNDO'}

    output: EnumProperty(
        name="Output",
        items=(
            ('BOTH', "Channels + RGBA", "One grayscale image per channel and one RGBA image"),
            ('CHANNELS', "Channels", "One grayscale image per channel"),
            ('RGBA', "RGBA", "One RGBA image"),
        ),
        default='BOTH',
    )
    channels: EnumProperty(
        name="Channels",
        items=channel_items,
        options={'ENUM_FLAG'},
        default={'R', 'G', 'B'},
        description="Channels baked to separate grayscale images",
    )
    resolution: EnumProperty(
        name="Resolution",
        items=(('512', "512", ""), ('1024', "1024", ""), ('2048', "2048", ""), ('4096', "4096", "")),
        default='1024',
    )
    uv_map: EnumProperty(name="UV Map", items=_uv_layer_items)
    overlap: EnumProperty(
        name="Overlapping UVs",
        items=(
            ('LAST', "Last", "Later faces overwrite earlier ones"),
            ('AVERAGE', "Average", "Average all faces that share the same UV space"),
            ('MAX', "Max", "Keep the highest value"),
        ),
        default='LAST',
        description="How to combine faces that share the same UV area (e.g. leaves on one UV shell)",
    )
    padding: IntProperty(name="Padding", default=4, min=0, max=64,
                         description="Grow colors this many pixels past the UV shell borders")
    name_prefix: StringProperty(
        name="Name",
        default="",
        description="Image name prefix (empty: '<Object>_VertexColor'). Suffix _R/_G/_B/_A/_RGBA is added",
    )
    save_png: BoolProperty(name="Save PNG", default=False,
                           description="Also save the images as PNG next to the .blend file")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and obj.mode in {'VERTEX_PAINT', 'OBJECT'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'output')
        if self.output in {'BOTH', 'CHANNELS'}:
            row = layout.row(align=True)
            row.prop(self, 'channels', expand=True)
        col = layout.column(align=True)
        col.prop(self, 'resolution')
        col.prop(self, 'uv_map')
        col.prop(self, 'overlap')
        col.prop(self, 'padding')
        layout.prop(self, 'name_prefix')
        layout.prop(self, 'save_png')

    def _store_image(self, name, w, h, rgba):
        img = bpy.data.images.get(name)
        if img is not None and (img.size[0] != w or img.size[1] != h):
            bpy.data.images.remove(img)
            img = None
        if img is None:
            img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=False)
        img.pixels.foreach_set(np.ascontiguousarray(rgba, dtype=np.float32).ravel())
        img.update()
        return img

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        vcol = get_active_color_attribute(mesh)
        if vcol is None:
            self.report({'ERROR'}, "Mesh has no color attribute to bake")
            return {'CANCELLED'}
        if not mesh.uv_layers:
            self.report({'ERROR'}, "Mesh has no UV map")
            return {'CANCELLED'}
        uv_layer = mesh.uv_layers.active if self.uv_map in {'', '__ACTIVE__'} else mesh.uv_layers.get(self.uv_map)
        if uv_layer is None:
            uv_layer = mesh.uv_layers.active

        n_loops = len(mesh.loops)
        uvs = np.empty(n_loops * 2)
        uv_layer.data.foreach_get('uv', uvs)
        uvs = uvs.reshape(n_loops, 2)
        if vcol.domain == 'POINT':
            loop_vert, _le, _lp, _ps, _pt = mesh_arrays(mesh)
            pts, _prop = read_corner_colors(vcol, len(mesh.vertices))
            colors = pts[loop_vert]
        else:
            colors, _prop = read_corner_colors(vcol, n_loops)

        mesh.calc_loop_triangles()
        n_tris = len(mesh.loop_triangles)
        tri_loops = np.empty(n_tris * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get('loops', tri_loops)
        tri_loops = tri_loops.reshape(n_tris, 3)

        size = int(self.resolution)
        img, filled = rasterize_uv_triangles(uvs, colors.astype(np.float64), tri_loops, (size, size), self.overlap)
        if self.padding > 0:
            img, filled = dilate(img, filled, self.padding)

        prefix = self.name_prefix.strip() or "{0}_VertexColor".format(obj.name)
        made = []
        if self.output in {'BOTH', 'CHANNELS'}:
            for cid in valid_channel_ids:
                if cid not in self.channels:
                    continue
                v = img[..., channel_id_to_idx(cid)]
                rgba = np.stack([v, v, v, np.ones_like(v)], axis=-1)
                made.append(self._store_image("{0}_{1}".format(prefix, cid), size, size, rgba))
        if self.output in {'BOTH', 'RGBA'}:
            made.append(self._store_image("{0}_RGBA".format(prefix), size, size, img))

        if not made:
            self.report({'WARNING'}, "Nothing to bake: no channel selected")
            return {'CANCELLED'}

        if self.save_png:
            folder = bpy.path.abspath("//")
            if not bpy.data.filepath or not folder:
                self.report({'WARNING'}, "Save the .blend file first to save PNG images next to it")
            else:
                import os
                for im in made:
                    im.filepath_raw = os.path.join(folder, im.name + ".png")
                    im.file_format = 'PNG'
                    im.save()

        # show the last image in an open Image Editor, if there is one
        screen = context.screen
        if screen is not None:
            for area in screen.areas:
                if area.type == 'IMAGE_EDITOR':
                    area.spaces.active.image = made[-1]
                    break

        self.report({'INFO'}, "Baked: " + ", ".join(im.name for im in made))
        return {'FINISHED'}
