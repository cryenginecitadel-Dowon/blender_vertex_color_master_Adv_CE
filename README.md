# Vertex Color Master Adv CE

**Vertex Color Master, updated for current Blender and extended for CryEngine asset production.**

This is a fork of [Vertex Color Master](https://github.com/andyp123/blender_vertex_color_master) by Andrew Palmer.
It has two goals:

1. **Keep VCM working on current Blender.** Update the add-on to Blender's color attribute system and extension format so it runs on Blender 4.2+ (targeting 5.3).
2. **Help with CryEngine asset vertex color work.** Add tools that automate the vertex color setups CryEngine expects, starting with vegetation **Detail Bending**.

> For documentation of the original VCM tools (channel isolation, data transfer, gradients, pie menu, etc.), please refer to the [original project page](https://github.com/andyp123/blender_vertex_color_master). This README only covers what this fork changes and adds.

---

## Why this fork?

Vertex Color Master is one of the most useful vertex color tools for Blender, but its last stable release was built for Blender 3.1 and earlier. Since Blender 3.2 the vertex color data model changed (`vertex_colors` → `color_attributes`), and the add-on stopped working reliably.

At the same time, CryEngine assets rely heavily on vertex colors that are tedious to paint by hand. Vegetation is the clearest case: every plant needs a carefully painted RGB setup for Detail Bending, and every leaf of every plant has to be painted consistently. Doing this by hand is slow, error prone and hard to reproduce across LODs.

This fork keeps the original VCM workflow intact and adds CryEngine-focused automation on top of it.

---

## What's changed

### Blender compatibility
- Packaged as a Blender **extension** (`blender_manifest.toml`), installable with *Install from Disk*.
- Uses the modern `color_attributes` API instead of the deprecated `vertex_colors`.
- Handles both *Face Corner* and *Point* color attributes (point attributes are converted to face corner for painting).
- Targets **Blender 5.3**, minimum **Blender 4.2**.
- **Brush colors follow Blender 5.x Unified Color.** Since Blender 5.0 the paint color is usually the shared (unified) color of the paint mode, and in 5.3 the *Use Unified Color* toggle is stored per brush. The color swatches in the VCM panel, *Match Active Channels*, *Use Grayscale*, color flip and the gradient tools now read and write the color you actually paint with.
- **Isolate Channel keeps brush colors in sync with undo.** The original brush colors are kept outside the undo history, so after *Isolate*, *Apply* or *Discard*, Ctrl+Z / Ctrl+Shift+Z and the Redo panel always leave the brush grayscale while a channel is isolated and restore the original colors when it is not.
- **Brush switching works with brush assets.** *Mix / Add / Sub* only change the blend mode of the current paint brush; when the brush type has to change (Blur ↔ Paint), a matching brush is found in Blender's bundled Vertex Paint brushes (*Paint Soft* first) instead of relying on fixed brush names.
- **Redo panel fixes** (Adjust Last Operation), which the original author lists as an open issue for the Blender 4.x port:
  - *Linear / Circular Gradient* can be adjusted after drawing (colors, circular, hue blend).
  - *Random Mesh Island Colors*, *Islands* and *Blur Channel Values* no longer switch to Edit / Weight Paint mode internally; they work directly on mesh data, which is also faster.
  - *Fill*, *Invert* and *Posterize* remember the channels they were run on, and the channels can be changed in the Redo panel.

### CryEngine Detail Bending (new)

<img src="README_img/vcm_adv_ce_detail_bending.gif" width="802" alt="CryEngine Detail Bending in Vertex Color Master Adv CE">

CryEngine vegetation uses vertex colors to drive Detail Bending:

| Channel | Purpose in CryEngine | What the tool paints |
|---|---|---|
| **R** | Leaf edge flutter | 0 on the leaf midrib → 1 (255) on the leaf edge |
| **G** | Per-leaf phase variation | One random value per leaf, so leaves move out of sync |
| **B** | Leaf bending (Z) | 0 at the leaf base / root → 1 at the leaf tip |

**Auto Paint RGB** analyzes the mesh and its UV shells and paints all three channels in one click:

- **Leaf detection:** faces that are connected in 3D *and* continuous in UV are treated as one leaf. Several leaves sharing the same (overlapping) UV shell are still handled one by one.
- **Leaf orientation:** the leaf axis comes from the UV shell shape, and the base is the end closest to the plant root. A fixed *UV V Up / V Down* layout can also be used.
- **Edge detection (R), chosen per leaf:**
  - *Solid leaves* (large single-plane leaves): every vertex on the open mesh border gets full red, with a smooth falloff toward the midrib.
  - *Split leaves* (palm fronds, slit or pinnate leaves): red follows the local leaf width, so the slits don't flood the whole leaf with red.
- **Exact byte values:** a painted 1.0 is stored as exactly 255, so the engine reads what you painted.
- Works with paint masks, an optional stem vertex group, and the Redo panel for live tuning.

You'll find it in the **VCM** sidebar tab in Vertex Paint mode, in its own **CryEngine Option** panel (kept apart from the original VCM tools) under **Detail Bending**. Use *Auto Paint RGB* for a full setup, or *R Edge / G Phase / B Bend* to re-paint a single channel.

### New general vertex color tools
Added to the main **Vertex Color Master** panel (*Misc Operations*), useful for any asset:

- **Ambient Occlusion**: computes AO per vertex with ray casts on the mesh (no render bake) and writes it to the active channels, e.g. RGB, or Alpha only. *Two Sided* mode handles thin leaves and cards. Samples, distance, strength, gamma and smoothing can be tuned in the Redo panel.

  <img src="README_img/vcm_ambient_occlusion.gif" width="872" alt="Ambient Occlusion">

- **Gradient from Selection**: 0 at the selected vertices → 1 at the farthest vertex, measured *along the surface* (follows stems and branches) or in a straight line. Handy for root-to-tip gradients.

  <img src="README_img/vcm_gradient_from_selection.gif" width="872" alt="Gradient from Selection">

- **Bake to Texture**: bakes vertex colors to images in UV space, as grayscale images per channel and/or one RGBA image. Values are copied exactly (255 stays 255), with padding and options for overlapping UV shells. Images can also be saved as PNG.

  <img src="README_img/vcm_bake_to_texture.gif" width="872" alt="Bake to Texture">

The panel title shows the installed version (e.g. *Vertex Color Master v0.94.0*).

---

## Installation

1. Download the latest `vertex_color_master-x.x.x.zip` from [Releases](../../releases).
2. In Blender: **Edit → Preferences → Get Extensions → ⌄ → Install from Disk…** and select the zip.
3. If the original Vertex Color Master is installed with the same id, it will be replaced.

---

## Roadmap

- **Redo panel:** fixed in 0.92.0 / 0.93.0 for the gradient, island, blur, channel and isolate tools.
- **More CryEngine vertex color helpers:** additional setups used by CryEngine assets beyond vegetation bending.

Feedback and issue reports from CryEngine artists are very welcome.

---

## Version history

| Version | Changes |
|---|---|
| 0.94.0 | CryEngine Option panel, Ambient Occlusion, Gradient from Selection, Bake to Texture, version in panel title |
| 0.93.0 | Blender 5.x Unified Color support, undo-safe Isolate brush colors, brush asset switching for Mix / Add / Sub / Blur |
| 0.92.0 | Redo panel fixes: gradient, island colors, channel blur, Fill / Invert / Posterize channels |
| 0.91.3 | Split leaves are detected automatically; the red channel method is chosen per leaf |
| 0.91.2 | Red channel paints the open mesh border at full value |
| 0.91.1 | Option to clear unchecked channels to 0 |
| 0.91.0 | CryEngine Detail Bending automatic RGB painting |
| 0.90.0 | Vertex Color Master updated for Blender 5.3 (color attributes, extension format) |

---

## Credits & license

- Original add-on: **[Vertex Color Master](https://github.com/andyp123/blender_vertex_color_master)** by **Andrew Palmer**.
- Blender 5.3 update and CryEngine features: **cryenginecitadel-Dowon**.

Licensed under the **GNU General Public License v3.0 or later**, the same as the original project.
