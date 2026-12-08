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
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
)
from mathutils import Color
from .vcm_globals import *
from .vcm_helpers import get_color_attributes, get_paint_color_source


class VertexColorMasterProperties(bpy.types.PropertyGroup):

    def update_active_channels(self, context):
        if self.use_grayscale or not self.match_brush_to_active_channels:
            return None

        brush = get_paint_color_source(context)
        if brush is None:
            return None

        active_channels = self.active_channels
        draw_color = [0.0, 0.0, 0.0]
        if red_id in active_channels:
            draw_color[0] = 1.0
        if green_id in active_channels:
            draw_color[1] = 1.0
        if blue_id in active_channels:
            draw_color[2] = 1.0

        brush.color = draw_color
        return None

    def update_brush_value_isolate(self, context):
        brush = get_paint_color_source(context)
        if brush is None:
            return None

        v1 = self.brush_value_isolate
        v2 = self.brush_secondary_value_isolate
        brush.color = Color((v1, v1, v1))
        brush.secondary_color = Color((v2, v2, v2))
        return None

    def toggle_grayscale(self, context):
        brush = get_paint_color_source(context)
        if brush is None:
            return None

        if self.use_grayscale:
            self.brush_color = brush.color
            self.brush_secondary_color = brush.secondary_color

            v1 = self.brush_value_isolate
            v2 = self.brush_secondary_value_isolate
            brush.color = Color((v1, v1, v1))
            brush.secondary_color = Color((v2, v2, v2))
        else:
            brush.color = self.brush_color
            brush.secondary_color = self.brush_secondary_color

        return None

    active_channels: EnumProperty(
        name="Active Channels",
        options={'ENUM_FLAG'},
        items=channel_items,
        description="Which channels to enable.",
        default={'R', 'G', 'B'},
        update=update_active_channels
    )

    match_brush_to_active_channels: BoolProperty(
        name="Match Active Channels",
        default=True,
        description="Change the brush color to match the active channels.",
        update=update_active_channels
    )

    use_grayscale: BoolProperty(
        name="Use Grayscale",
        default=False,
        description="Show grayscale values instead of RGB colors.",
        update=toggle_grayscale
    )

    brush_color: FloatVectorProperty(
        name="Brush Color",
        description="Brush primary color.",
        default=(1.0, 0.0, 0.0)
    )

    brush_secondary_color: FloatVectorProperty(
        name="Brush Secondary Color",
        description="Brush secondary color.",
        default=(1.0, 0.0, 0.0)
    )

    brush_value_isolate: FloatProperty(
        name="Brush Value",
        description="Value of the brush color.",
        default=1.0,
        min=0.0, max=1.0,
        update=update_brush_value_isolate
    )

    brush_secondary_value_isolate: FloatProperty(
        name="Brush Secondary Value",
        description="Value of the brush secondary color.",
        default=0.0,
        min=0.0, max=1.0,
        update=update_brush_value_isolate
    )

    def vcol_layer_items(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return [("{0} {1}".format(type_normal, "Normals"), "Normals", "")]

        mesh = obj.data
        attrs = get_color_attributes(mesh)

        items = [] if attrs is None else [
            ("{0} {1}".format(type_vcol, attr.name), attr.name, "")
            for attr in attrs
        ]
        ext = [] if obj.vertex_groups is None else [
            ("{0} {1}".format(type_vgroup, group.name), "W: " + group.name, "")
            for group in obj.vertex_groups
        ]
        items.extend(ext)
        ext = [] if mesh.uv_layers is None else [
            ("{0} {1}".format(type_uv, uv.name), "UV: " + uv.name, "")
            for uv in mesh.uv_layers
        ]
        items.extend(ext)
        items.append(("{0} {1}".format(type_normal, "Normals"), "Normals", ""))

        return items

    src_vcol_id: EnumProperty(
        name="Source Layer",
        items=vcol_layer_items,
        description="Source (Src) color attribute or data layer.",
    )

    src_channel_id: EnumProperty(
        name="Source Channel",
        items=channel_items,
        description="Source (Src) color channel."
    )

    dst_vcol_id: EnumProperty(
        name="Destination Layer",
        items=vcol_layer_items,
        description="Destination (Dst) color attribute or data layer.",
    )

    dst_channel_id: EnumProperty(
        name="Destination Channel",
        items=channel_items,
        description="Destination (Dst) color channel."
    )

    channel_blend_mode: EnumProperty(
        name="Channel Blend Mode",
        items=channel_blend_mode_items,
        description="Channel blending operation.",
    )


class VertexColorMasterIsolateBrush(bpy.types.PropertyGroup):
    """
    Brush colors saved while a channel is isolated.
    Stored on the Window Manager because it is not part of undo: after Ctrl+Z / Redo
    the original colors are still known and the brush can follow the mesh state.
    """
    saved: BoolProperty(default=False)
    color: FloatVectorProperty(subtype='COLOR', size=3, min=0.0, max=1.0, default=(1.0, 1.0, 1.0))
    secondary_color: FloatVectorProperty(subtype='COLOR', size=3, min=0.0, max=1.0, default=(0.0, 0.0, 0.0))
