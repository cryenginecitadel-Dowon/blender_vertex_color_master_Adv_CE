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
import bmesh
import random
from math import fmod
from mathutils import Color, Vector
from .vcm_globals import *


# =====================================================================
# Blender 4.x / 5.3 Color Attribute Compatibility Layer
# =====================================================================

def get_color_attributes(mesh):
    """Return mesh color_attributes collection (replaces deprecated mesh.vertex_colors)."""
    return getattr(mesh, "color_attributes", None)


def get_active_color_attribute(mesh):
    """Return the active color attribute, falling back to render color or first available."""
    attrs = get_color_attributes(mesh)
    if not attrs or len(attrs) == 0:
        return None
    if attrs.active_color is not None:
        return attrs.active_color
    if getattr(attrs, "active", None) is not None:
        return attrs.active
    return attrs[0]


def set_active_color_attribute(mesh, attr):
    """Set active color attribute safely in Blender 4.x/5.3."""
    attrs = get_color_attributes(mesh)
    if not attrs or attr is None:
        return
    attrs.active_color = attr
    try:
        attrs.active = attr
    except Exception:
        pass


def create_color_attribute(mesh, name="Attribute", domain='CORNER', data_type='BYTE_COLOR'):
    """Create a new color attribute compatible with Vertex Paint (CORNER domain)."""
    attrs = get_color_attributes(mesh)
    if attrs is None:
        return None
    attr = attrs.new(name=name, type=data_type, domain=domain)
    set_active_color_attribute(mesh, attr)
    return attr


def remove_color_attribute(mesh, attr):
    """Safely remove a color attribute."""
    attrs = get_color_attributes(mesh)
    if attrs and attr is not None:
        attrs.remove(attr)


def iter_attr_loop_indices(mesh, attr, loop_index, loop):
    """Map loop_index to attribute data index depending on domain (CORNER vs POINT)."""
    if attr.domain == 'POINT':
        return loop.vertex_index
    return loop_index


def get_attr_color(attr, idx):
    """Read RGBA tuple/list from color attribute item."""
    c = attr.data[idx].color
    if len(c) >= 4:
        return [c[0], c[1], c[2], c[3]]
    return [c[0], c[1], c[2], 1.0]


def set_attr_color(attr, idx, rgba):
    """Write RGBA values back to color attribute item."""
    c = attr.data[idx].color
    if len(c) >= 4:
        attr.data[idx].color = (rgba[0], rgba[1], rgba[2], rgba[3])
    else:
        attr.data[idx].color = (rgba[0], rgba[1], rgba[2])


def ensure_corner_domain_for_paint(mesh, attr):
    """
    Vertex Paint and bmesh.loops.layers.color require CORNER (Face Corner) domain.
    If an attribute is on POINT domain, convert/duplicate it to CORNER or handle safely.
    """
    if attr is None:
        return None
    if attr.domain == 'CORNER':
        return attr
    # Convert POINT color attribute to CORNER so Vertex Paint & loop operations work seamlessly
    attrs = get_color_attributes(mesh)
    temp_name = attr.name
    point_colors = [get_attr_color(attr, i) for i in range(len(attr.data))]
    data_type = attr.data_type if attr.data_type in {'BYTE_COLOR', 'FLOAT_COLOR'} else 'BYTE_COLOR'
    attrs.remove(attr)
    new_attr = attrs.new(name=temp_name, type=data_type, domain='CORNER')
    for loop_idx, loop in enumerate(mesh.loops):
        set_attr_color(new_attr, loop_idx, point_colors[loop.vertex_index])
    set_active_color_attribute(mesh, new_attr)
    return new_attr


# =====================================================================
# Brush color (Blender 5.x: Unified Color per paint mode)
# =====================================================================

def get_unified_paint_settings(context):
    """
    Unified paint settings for Vertex Paint.
    Blender 5.0+: per mode (tool_settings.vertex_paint.unified_paint_settings).
    Older: scene wide (tool_settings.unified_paint_settings).
    """
    ts = context.tool_settings
    vp = getattr(ts, "vertex_paint", None)
    ups = getattr(vp, "unified_paint_settings", None) if vp else None
    if ups is None:
        ups = getattr(ts, "unified_paint_settings", None)
    return ups


def get_paint_color_source(context):
    """
    The data block whose .color / .secondary_color are actually used for painting:
    the unified settings when 'Unified Color' is on, otherwise the active brush.
    Where the toggle lives depends on the Blender version (brush in 5.3+,
    unified settings before). None if neither exists.
    """
    ups = get_unified_paint_settings(context)
    vp = getattr(context.tool_settings, "vertex_paint", None)
    brush = getattr(vp, "brush", None) if vp else None

    # Blender 5.3+: the 'Use Unified Color' toggle lives on each brush.
    if brush is not None and hasattr(brush, "use_unified_color"):
        return ups if (brush.use_unified_color and ups is not None) else brush

    # Blender 5.0 - 5.2 (per mode) and older (scene wide): toggle on the unified settings.
    if ups is not None and getattr(ups, "use_unified_color", False):
        return ups
    return brush


# =====================================================================
# Vertex Paint brush switching (Blender 4.3+ brush assets)
# =====================================================================

def vertex_brush_type(brush):
    """'DRAW' / 'BLUR' / 'AVERAGE' / 'SMEAR' (property renamed in Blender 4.3)."""
    if brush is None:
        return None
    for attr in ("vertex_brush_type", "vertex_tool"):
        if hasattr(brush, attr):
            return getattr(brush, attr)
    return None


_ESSENTIALS_VERTEX_FILE = "essentials_brushes-mesh_vertex.blend"


def essentials_vertex_brush_names():
    """Brush names inside Blender's bundled Vertex Paint essentials file (names only, nothing is loaded)."""
    import os
    try:
        path = os.path.join(bpy.utils.system_resource('DATAFILES'), "assets", "brushes", _ESSENTIALS_VERTEX_FILE)
        if not os.path.exists(path):
            return []
        with bpy.data.libraries.load(path, assets_only=True) as (data_from, _data_to):
            return list(data_from.brushes)
    except Exception:
        return []


def activate_vertex_brush(context, kind):
    """
    Make a Vertex Paint brush of the given type ('DRAW' or 'BLUR') active.
    Blender 4.3+: brushes are assets and Paint.brush is read-only, so they are
    activated with brush.asset_activate. The essentials file is searched by name
    and the result is verified, because brush names differ between versions.
    Returns True on success.
    """
    vp = getattr(context.tool_settings, "vertex_paint", None)
    if vp is None:
        return False

    def ok():
        return vertex_brush_type(vp.brush) == kind

    if hasattr(bpy.ops.brush, "asset_activate"):
        names = essentials_vertex_brush_names()
        preferred = {
            'DRAW': ["Paint Soft", "Paint Hard", "Paint", "Draw"],
            'BLUR': ["Blur"],
        }[kind]
        keyword = "blur" if kind == 'BLUR' else "paint"
        candidates = [n for n in preferred if n in names]
        candidates += [n for n in names if keyword in n.lower() and n not in candidates]
        for name in candidates:
            try:
                bpy.ops.brush.asset_activate(
                    asset_library_type='ESSENTIALS',
                    relative_asset_identifier="brushes/{0}/Brush/{1}".format(_ESSENTIALS_VERTEX_FILE, name),
                )
            except Exception:
                continue
            if ok():
                return True
        # brushes stored in the current file
        for b in bpy.data.brushes:
            if getattr(b, "use_paint_vertex", False) and vertex_brush_type(b) == kind:
                try:
                    bpy.ops.brush.asset_activate(
                        asset_library_type='LOCAL',
                        relative_asset_identifier="Brush/{0}".format(b.name),
                    )
                except Exception:
                    continue
                if ok():
                    return True
        return ok()

    # Blender before 4.3: Paint.brush is writable
    for b in bpy.data.brushes:
        if getattr(b, "use_paint_vertex", False) and vertex_brush_type(b) == kind:
            try:
                vp.brush = b
                return True
            except Exception:
                pass
    return ok()


def isolate_brush_sync(context, fallback_color=None, fallback_secondary=None):
    """
    Make the paint colors follow the isolate state of the active mesh:
      - mesh isolated, colors not saved yet -> save colors, switch to grayscale
      - mesh not isolated, colors saved      -> restore saved colors
    Only acts on these transitions, so it is safe to call any time
    (operators, undo / redo handlers).
    """
    obj = getattr(context, "active_object", None)
    wm = getattr(context, "window_manager", None)
    if obj is None or obj.type != 'MESH' or wm is None:
        return
    store = getattr(wm, "vcm_isolate_brush", None)
    src = get_paint_color_source(context)
    if store is None or src is None:
        return

    isolated = get_isolated_channel_ids(get_active_color_attribute(obj.data)) is not None
    if isolated and not store.saved:
        store.color = tuple(src.color)
        store.secondary_color = tuple(src.secondary_color)
        store.saved = True
        settings = context.scene.vertex_color_master_settings
        v1 = settings.brush_value_isolate
        v2 = settings.brush_secondary_value_isolate
        src.color = (v1, v1, v1)
        src.secondary_color = (v2, v2, v2)
    elif not isolated:
        if store.saved:
            src.color = tuple(store.color)
            src.secondary_color = tuple(store.secondary_color)
            store.saved = False
        elif fallback_color is not None:
            # colors saved by an older version / before a file reload
            src.color = tuple(fallback_color)
            src.secondary_color = tuple(fallback_secondary)


# =====================================================================
# Core Math & Channel Utilities
# =====================================================================

def posterize(value, steps):
    if steps <= 0:
        return value
    return round(value * steps) / steps


def remap(value, min0, max0, min1, max1):
    r0 = max0 - min0
    if r0 == 0:
        return min1
    r1 = max1 - min1
    return ((value - min0) * r1) / r0 + min1


def channel_id_to_idx(cid):
    if cid == red_id:
        return 0
    if cid == green_id:
        return 1
    if cid == blue_id:
        return 2
    if cid == alpha_id:
        return 3
    return 0


def get_active_channel_mask(active_channels):
    return [True if cid in active_channels else False for cid in valid_channel_ids]


def get_isolated_channel_ids(vcol):
    if vcol is None:
        return None
    vcol_id = vcol.name
    prefix = isolate_mode_name_prefix
    prefix_len = len(prefix)

    if vcol_id.startswith(prefix) and len(vcol_id) > prefix_len + 3:
        iso_vcol_id = vcol_id[prefix_len + 3:]
        iso_channel_id = vcol_id[prefix_len + 1]
        if iso_channel_id in valid_channel_ids:
            return [iso_vcol_id, iso_channel_id]

    return None


def rgb_to_luminosity(color):
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


def convert_rgb_to_luminosity(mesh, src_vcol, dst_vcol, dst_channel_idx, dst_all_channels=False):
    if dst_all_channels:
        for loop_index, loop in enumerate(mesh.loops):
            s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
            d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
            c = get_attr_color(src_vcol, s_idx)
            lum = rgb_to_luminosity(c)
            dst_c = get_attr_color(dst_vcol, d_idx)
            dst_c[0] = lum
            dst_c[1] = lum
            dst_c[2] = lum
            set_attr_color(dst_vcol, d_idx, dst_c)
    else:
        for loop_index, loop in enumerate(mesh.loops):
            s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
            d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
            lum = rgb_to_luminosity(get_attr_color(src_vcol, s_idx))
            dst_c = get_attr_color(dst_vcol, d_idx)
            dst_c[dst_channel_idx] = lum
            set_attr_color(dst_vcol, d_idx, dst_c)
    mesh.update()


def copy_channel(mesh, src_vcol, dst_vcol, src_channel_idx, dst_channel_idx, swap=False,
                 dst_all_channels=False, alpha_mode='PRESERVE'):
    if dst_all_channels:
        for loop_index, loop in enumerate(mesh.loops):
            s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
            d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
            src_c = get_attr_color(src_vcol, s_idx)
            src_val = src_c[src_channel_idx]
            if alpha_mode == 'OVERWRITE':
                set_attr_color(dst_vcol, d_idx, [src_val, src_val, src_val, src_val])
            elif alpha_mode == 'FILL':
                set_attr_color(dst_vcol, d_idx, [src_val, src_val, src_val, 1.0])
            else:
                dst_c = get_attr_color(dst_vcol, d_idx)
                dst_c[0] = src_val
                dst_c[1] = src_val
                dst_c[2] = src_val
                set_attr_color(dst_vcol, d_idx, dst_c)
    else:
        if swap:
            for loop_index, loop in enumerate(mesh.loops):
                s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
                d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
                src_c = get_attr_color(src_vcol, s_idx)
                dst_c = get_attr_color(dst_vcol, d_idx)
                src_val = src_c[src_channel_idx]
                dst_val = dst_c[dst_channel_idx]
                if src_vcol == dst_vcol and s_idx == d_idx:
                    src_c[dst_channel_idx] = src_val
                    src_c[src_channel_idx] = dst_val
                    set_attr_color(src_vcol, s_idx, src_c)
                else:
                    dst_c[dst_channel_idx] = src_val
                    src_c[src_channel_idx] = dst_val
                    set_attr_color(dst_vcol, d_idx, dst_c)
                    set_attr_color(src_vcol, s_idx, src_c)
        else:
            for loop_index, loop in enumerate(mesh.loops):
                s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
                d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
                src_val = get_attr_color(src_vcol, s_idx)[src_channel_idx]
                dst_c = get_attr_color(dst_vcol, d_idx)
                dst_c[dst_channel_idx] = src_val
                set_attr_color(dst_vcol, d_idx, dst_c)

    mesh.update()


def blend_channels(mesh, src_vcol, dst_vcol, src_channel_idx, dst_channel_idx, result_channel_idx, operation='ADD'):
    for loop_index, loop in enumerate(mesh.loops):
        s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
        d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
        src = get_attr_color(src_vcol, s_idx)[src_channel_idx]
        dst_c = get_attr_color(dst_vcol, d_idx)
        dst = dst_c[dst_channel_idx]

        if operation == 'ADD':
            val = max(0.0, min(src + dst, 1.0))
        elif operation == 'SUB':
            val = max(0.0, min(src - dst, 1.0))
        elif operation == 'MUL':
            val = src * dst
        elif operation == 'DIV':
            val = 0.0 if src == 0.0 else 1.0 if dst == 0.0 else src / dst
        elif operation == 'LIGHTEN':
            val = src if src > dst else dst
        elif operation == 'DARKEN':
            val = src if src < dst else dst
        elif operation == 'MIX':
            val = src
        else:
            return

        dst_c[result_channel_idx] = val
        set_attr_color(dst_vcol, d_idx, dst_c)

    mesh.update()


def uvs_to_color(mesh, src_uv, dst_vcol, dst_u_idx=0, dst_v_idx=1):
    for loop_index, loop in enumerate(mesh.loops):
        d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
        c = get_attr_color(dst_vcol, d_idx)
        uv = src_uv.data[loop_index].uv
        u = fmod(uv[0], 1.0)
        v = fmod(uv[1], 1.0)
        c[dst_u_idx] = u + 1.0 if u < 0 else u
        c[dst_v_idx] = v + 1.0 if v < 0 else v
        set_attr_color(dst_vcol, d_idx, c)

    mesh.update()


def color_to_uvs(mesh, src_vcol, dst_uv, src_u_idx=0, src_v_idx=1):
    for loop_index, loop in enumerate(mesh.loops):
        s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
        c = get_attr_color(src_vcol, s_idx)
        dst_uv.data[loop_index].uv = [c[src_u_idx], c[src_v_idx]]

    mesh.update()


def get_custom_normals(obj):
    """Blender 4.1+ / 5.3 compatible loop normals retrieval (calc_normals_split was removed in 4.1)."""
    mesh = obj.data
    if hasattr(mesh, "calc_normals_split"):
        mesh.calc_normals_split()
    if hasattr(mesh, "corner_normals"):
        return [cn.vector.copy() for cn in mesh.corner_normals]
    return [loop.normal.copy() for loop in mesh.loops]


def normals_to_color(mesh, normals, dst_vcol):
    for loop_index, loop in enumerate(mesh.loops):
        d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
        c = get_attr_color(dst_vcol, d_idx)
        n = normals[loop_index]
        c[0] = remap(n[0], -1.0, 1.0, 0.0, 1.0)
        c[1] = remap(n[1], -1.0, 1.0, 0.0, 1.0)
        c[2] = remap(n[2], -1.0, 1.0, 0.0, 1.0)
        set_attr_color(dst_vcol, d_idx, c)

    mesh.update()


def color_to_normals(mesh, src_vcol):
    """Blender 4.1+ / 5.3 compatible custom split normals assignment."""
    if hasattr(mesh, "create_normals_split") and not mesh.has_custom_normals:
        mesh.create_normals_split()
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True

    clnors = [Vector((0.0, 0.0, 1.0))] * len(mesh.loops)

    for loop_index, loop in enumerate(mesh.loops):
        s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
        c = get_attr_color(src_vcol, s_idx)
        n = Vector([remap(channel, 0.0, 1.0, -1.0, 1.0) for channel in c[0:3]])
        if n.length > 0.0:
            n.normalize()
        else:
            n = Vector((0.0, 0.0, 1.0))
        clnors[loop_index] = n

    mesh.normals_split_custom_set(clnors)
    mesh.update()


def weights_to_color(mesh, src_vgroup_idx, dst_vcol, dst_channel_idx, all_channels=False):
    vertex_weights = [0.0] * len(mesh.vertices)

    for i, vert in enumerate(mesh.vertices):
        for group in vert.groups:
            if group.group == src_vgroup_idx:
                vertex_weights[i] = group.weight
                break

    for loop_index, loop in enumerate(mesh.loops):
        d_idx = iter_attr_loop_indices(mesh, dst_vcol, loop_index, loop)
        weight = vertex_weights[loop.vertex_index]
        c = get_attr_color(dst_vcol, d_idx)
        if not all_channels:
            c[dst_channel_idx] = weight
        else:
            c[0] = weight
            c[1] = weight
            c[2] = weight
        set_attr_color(dst_vcol, d_idx, c)

    mesh.update()


def color_to_weights(obj, src_vcol, src_channel_idx, dst_vgroup_idx):
    mesh = obj.data
    vertex_values = [[0.0, 0] for _ in range(len(mesh.vertices))]

    for loop_index, loop in enumerate(mesh.loops):
        s_idx = iter_attr_loop_indices(mesh, src_vcol, loop_index, loop)
        vi = loop.vertex_index
        vertex_values[vi][0] += get_attr_color(src_vcol, s_idx)[src_channel_idx]
        vertex_values[vi][1] += 1

    group = obj.vertex_groups[dst_vgroup_idx]
    for i in range(len(mesh.vertices)):
        cnt = vertex_values[i][1]
        weight = 0.0 if cnt == 0 else vertex_values[i][0] / cnt
        group.add([i], weight, 'REPLACE')

    mesh.update()


def _get_selected_loop_indices(mesh):
    """Yield (loop_index, loop) respecting Face or Vertex paint masks."""
    if mesh.use_paint_mask:
        for face in mesh.polygons:
            if face.select:
                for loop_index in face.loop_indices:
                    yield loop_index, mesh.loops[loop_index]
    elif mesh.use_paint_mask_vertex:
        verts = mesh.vertices
        for loop_index, loop in enumerate(mesh.loops):
            if verts[loop.vertex_index].select:
                yield loop_index, loop
    else:
        for loop_index, loop in enumerate(mesh.loops):
            yield loop_index, loop


def quick_fill_selected(mesh, vcol, color):
    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        c = get_attr_color(vcol, d_idx)
        c[0] = color[0]
        c[1] = color[1]
        c[2] = color[2]
        set_attr_color(vcol, d_idx, c)
    mesh.update()


def fill_selected(mesh, vcol, color, active_channels):
    use_r = red_id in active_channels
    use_g = green_id in active_channels
    use_b = blue_id in active_channels
    use_a = alpha_id in active_channels

    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        c = get_attr_color(vcol, d_idx)
        if use_r:
            c[0] = color[0]
        if use_g:
            c[1] = color[1]
        if use_b:
            c[2] = color[2]
        if use_a and len(color) > 3:
            c[3] = color[3]
        set_attr_color(vcol, d_idx, c)
    mesh.update()


def invert_selected(mesh, vcol, active_channels):
    use_r = red_id in active_channels
    use_g = green_id in active_channels
    use_b = blue_id in active_channels
    use_a = alpha_id in active_channels

    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        c = get_attr_color(vcol, d_idx)
        if use_r:
            c[0] = 1.0 - c[0]
        if use_g:
            c[1] = 1.0 - c[1]
        if use_b:
            c[2] = 1.0 - c[2]
        if use_a:
            c[3] = 1.0 - c[3]
        set_attr_color(vcol, d_idx, c)
    mesh.update()


def posterize_selected(mesh, vcol, steps, active_channels):
    use_r = red_id in active_channels
    use_g = green_id in active_channels
    use_b = blue_id in active_channels
    use_a = alpha_id in active_channels

    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        c = get_attr_color(vcol, d_idx)
        if use_r:
            c[0] = posterize(c[0], steps)
        if use_g:
            c[1] = posterize(c[1], steps)
        if use_b:
            c[2] = posterize(c[2], steps)
        if use_a:
            c[3] = posterize(c[3], steps)
        set_attr_color(vcol, d_idx, c)
    mesh.update()


def remap_selected(mesh, vcol, min0, max0, min1, max1, active_channels):
    use_r = red_id in active_channels
    use_g = green_id in active_channels
    use_b = blue_id in active_channels
    use_a = alpha_id in active_channels

    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        c = get_attr_color(vcol, d_idx)
        if use_r:
            c[0] = remap(c[0], min0, max0, min1, max1)
        if use_g:
            c[1] = remap(c[1], min0, max0, min1, max1)
        if use_b:
            c[2] = remap(c[2], min0, max0, min1, max1)
        if use_a:
            c[3] = remap(c[3], min0, max0, min1, max1)
        set_attr_color(vcol, d_idx, c)
    mesh.update()


def adjust_hsv(mesh, vcol, h_offset, s_offset, v_offset, colorize):
    for loop_index, loop in _get_selected_loop_indices(mesh):
        d_idx = iter_attr_loop_indices(mesh, vcol, loop_index, loop)
        orig = get_attr_color(vcol, d_idx)
        c = Color(orig[:3])
        if colorize:
            c.h = fmod(0.5 + h_offset, 1.0)
        else:
            c.h = fmod(1.0 + c.h + h_offset, 1.0)
        c.s = max(0.0, min(c.s + s_offset, 1.0))
        c.v = max(0.0, min(c.v + v_offset, 1.0))
        set_attr_color(vcol, d_idx, [c[0], c[1], c[2], orig[3]])
    mesh.update()


def find_mesh_islands_bmesh(bm, target_faces):
    """Fast pure-BMesh BFS island finder (avoids slow bpy.ops.mesh.select_linked / hide)."""
    target_set = set(target_faces)
    visited = set()
    islands = []

    for start_face in target_faces:
        if start_face in visited:
            continue
        island = []
        stack = [start_face]
        visited.add(start_face)
        while stack:
            f = stack.pop()
            island.append(f)
            for edge in f.edges:
                for linked_face in edge.link_faces:
                    if linked_face in target_set and linked_face not in visited:
                        visited.add(linked_face)
                        stack.append(linked_face)
        islands.append(island)

    return islands


def set_island_colors_per_channel(mesh, rgba_mask, merge_similar, vmin, vmax):
    """Random value per mesh island for the masked RGBA channels (no mode switching)."""
    from .vcm_meshdata import (
        selected_face_mask, mesh_face_islands, island_loop_indices,
        read_corner_colors, write_corner_colors,
    )

    active_attr = get_active_color_attribute(mesh)
    if active_attr is None:
        active_attr = create_color_attribute(mesh, name="Attribute")
    active_attr = ensure_corner_domain_for_paint(mesh, active_attr)

    islands, poly_start, poly_total = mesh_face_islands(mesh, selected_face_mask(mesh))
    colors, prop = read_corner_colors(active_attr, len(mesh.loops))

    island_colors = {}
    vrange = abs(vmax - vmin)

    for island in islands:
        face_count = len(island)
        if merge_similar and face_count in island_colors:
            rgba_values = island_colors[face_count]
        else:
            rgba_values = [(vmin + random.random() * vrange) for _ in range(4)]
            island_colors[face_count] = rgba_values

        L = island_loop_indices(island, poly_start, poly_total)
        for i in range(4):
            if rgba_mask[i]:
                colors[L, i] = rgba_values[i]

    write_corner_colors(mesh, active_attr, colors, prop)


def get_layer_info(context):
    settings = context.scene.vertex_color_master_settings

    d = ' '
    s = settings.src_vcol_id
    if not s or d not in s:
        src_type, src_id = type_vcol, ""
    else:
        src_type = s[:s.find(d)]
        src_id = s[s.find(d) + 1:]

    s = settings.dst_vcol_id
    if not s or d not in s:
        dst_type, dst_id = type_vcol, ""
    else:
        dst_type = s[:s.find(d)]
        dst_id = s[s.find(d) + 1:]

    return [src_type, src_id, dst_type, dst_id]


def get_validated_input(context, get_src, get_dst):
    settings = context.scene.vertex_color_master_settings
    obj = context.active_object
    mesh = obj.data
    attrs = get_color_attributes(mesh)

    rv = {}
    message = None

    layer_info = get_layer_info(context)
    src_type = layer_info[0]
    src_id = layer_info[1]
    dst_type = layer_info[2]
    dst_id = layer_info[3]

    if message is None:
        if (src_type == type_vcol or dst_type == type_vcol) and (attrs is None or len(attrs) == 0):
            message = "Object has no color attributes."
        if (src_type == type_vgroup or dst_type == type_vgroup) and len(obj.vertex_groups) == 0:
            message = "Object has no vertex groups."
        if (src_type == type_uv or dst_type == type_uv) and len(mesh.uv_layers) == 0:
            message = "Object has no uv layers."

    if get_src and message is None:
        if src_type == type_vcol:
            if attrs and src_id in attrs:
                rv['src_vcol'] = attrs[src_id]
                rv['src_channel_idx'] = channel_id_to_idx(settings.src_channel_id)
            else:
                message = "Src color attribute is not valid."
        elif src_type == type_uv:
            if src_id in mesh.uv_layers:
                rv['src_uv'] = mesh.uv_layers[src_id]
            else:
                message = "Src UV layer is not valid."
        elif src_type == type_vgroup:
            src_vgroup_idx = -1
            for group in obj.vertex_groups:
                if group.name == src_id:
                    src_vgroup_idx = group.index
                    rv['src_vgroup_idx'] = src_vgroup_idx
                    break
            if src_vgroup_idx < 0:
                message = "Src vertex group is not valid."

    if get_dst and message is None:
        if dst_type == type_vcol:
            if attrs and dst_id in attrs:
                rv['dst_vcol'] = attrs[dst_id]
                rv['dst_channel_idx'] = channel_id_to_idx(settings.dst_channel_id)
            else:
                message = "Dst color attribute is not valid."
        elif dst_type == type_uv:
            if dst_id in mesh.uv_layers:
                rv['dst_uv'] = mesh.uv_layers[dst_id]
            else:
                message = "Dst UV layer is not valid."
        elif dst_type == type_vgroup:
            dst_vgroup_idx = -1
            for group in obj.vertex_groups:
                if group.name == dst_id:
                    dst_vgroup_idx = group.index
                    rv['dst_vgroup_idx'] = dst_vgroup_idx
                    break
            if dst_vgroup_idx < 0:
                message = "Dst vertex group is not valid."

    rv['error'] = message
    return rv
