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

"""Custom icons shipped in the add-on's icons/ folder."""

import os
import bpy

_previews = None
_ICON_FILES = {
    "bake": "bake_bread.png",
}


def register():
    global _previews
    import bpy.utils.previews
    _previews = bpy.utils.previews.new()
    folder = os.path.join(os.path.dirname(__file__), "icons")
    for key, filename in _ICON_FILES.items():
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            _previews.load(key, path, 'IMAGE')


def unregister():
    global _previews
    if _previews is not None:
        import bpy.utils.previews
        bpy.utils.previews.remove(_previews)
        _previews = None


def icon_id(key):
    """icon_value for layout calls, 0 if not available."""
    if _previews is None or key not in _previews:
        return 0
    return _previews[key].icon_id
