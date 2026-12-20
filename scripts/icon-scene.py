"""Builds assets/icon.blend, the Framebox app icon scene: a white strip of movie film running
left-right, with a little ghost in its middle frame, over a violet glitter field (the GUI accent, #8B5CF6).

It starts from the scalencrop icon scene (orthographic top-down camera, three area lights, world,
the "SilverGlitter" material and the star-streak glare), so it needs that .blend; the result is
committed, so this only reruns when the design changes. Render with scripts/render-icon.sh.

usage: Blender -b /path/to/scalencrop/assets/icon.blend --python scripts/icon-scene.py -- assets/icon.blend

How it looks the way it does:
- The glitter is scalencrop's material with a violet colour ramp on a plane under everything.
- The film and ghost are solid, unbevelled shapes. Camera rays see them as flat pure white (an
  emission exactly 1.0 after the scene's -0.5 exposure); every other ray sees an off-white surface.
  So they look like a flat 2D overlay but still shadow the glitter and block its reflections of
  the bright world, which darkens it around them.
- The ghost's eyes and mouth are flat near-black shapes on top (no bevel: it disappears when small).
"""
import math
import os
import sys

import bpy

out = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
scene = bpy.context.scene
for name in ("CropA", "CropB"):
    bpy.data.objects.remove(bpy.data.objects[name])


# ------------------------------------------------------------------------------- materials

def glitter(name, ramp, emit):
    """scalencrop's glitter with another colour ramp."""
    m = bpy.data.materials["SilverGlitter"].copy()
    m.name = name
    els = m.node_tree.nodes["Color Ramp"].color_ramp.elements
    els[0].color, els[1].color = ramp
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = emit
    return m


def flat(name, color, indirect, rough=0.4):
    """Flat `color` to the camera; a plain surface of colour `indirect` to every other ray."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    lp, mix = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader")
    em, surf = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeBsdfPrincipled")
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = 2 ** -scene.view_settings.exposure  # 1.0 on screen
    surf.inputs["Base Color"].default_value = indirect
    surf.inputs["Roughness"].default_value = rough
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(surf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], o.inputs["Surface"])
    return m


# -------------------------------------------------------------------------------- geometry

def shape(name, splines, mat, z, extrude):
    """Flat outline(s) extruded into a slab, no bevel; nested splines become holes."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.fill_mode = "2D", "BOTH"
    cu.extrude, cu.bevel_depth = extrude, 0.0
    for pts in splines:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, (x, y) in zip(sp.points, pts):
            p.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    ob.location.z = z
    scene.collection.objects.link(ob)
    return ob


def rrect(cx, cy, w, h, r, n=6):
    """Rounded rectangle (r = 0: plain), counter-clockwise."""
    if r <= 0:
        return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    pts = []
    for qx, qy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + qx + r * math.cos(a), cy + qy + r * math.sin(a)))
    return pts


def ellipse(cx, cy, rx, ry, n=40):
    return [(cx + rx * math.cos(2 * math.pi * k / n), cy + ry * math.sin(2 * math.pi * k / n)) for k in range(n)]


def ghost_outline(cx, cy, w, h, scallops=3, n=24, flare=0.12, depth=0.1):
    """Sheet ghost: round dome, sides flaring out a little, a smooth wavy hem (sin^2, no sharp corners)."""
    r = w / 2
    top = cy + h / 2 - r
    pts = [(cx + r * math.cos(math.pi * k / n), top + r * math.sin(math.pi * k / n)) for k in range(n + 1)]
    wb = w * (1 + flare)
    hem = cy - h / 2 + depth
    for k in range(1, 9):
        f = k / 8
        pts.append((cx - r - (wb - w) / 2 * f * f, top + (hem - top) * f))
    m = scallops * 16
    for k in range(1, m):
        pts.append((cx - wb / 2 + wb * k / m, hem - depth * math.sin(math.pi * scallops * k / m) ** 2))
    for k in range(8, 0, -1):
        f = k / 8
        pts.append((cx + r + (wb - w) / 2 * f * f, top + (hem - top) * f))
    return pts


# ------------------------------------------------------------------------------------ scene

# violet glitter field (to match the GUI accent); the plane's object coordinates span the view, so its colour ramp runs corner to corner
bpy.ops.mesh.primitive_plane_add(size=2.8, location=(0, 0, -0.6))
field = bpy.context.object
field.name = "GlitterField"
field.data.materials.append(glitter("VioletGlitter", [(0.56, 0.38, 1.0, 1), (0.22, 0.04, 0.7, 1)], emit=(0.88, 0.82, 1.0, 1)))

white = flat("FlatWhite", (1, 1, 1, 1), indirect=(0.9, 0.9, 0.93, 1))
ink = flat("FlatInk", (0.008, 0.008, 0.014, 1), indirect=(0, 0, 0, 1))

# film running left-right: three frames (the outer two cut off by the icon's edges), sprocket holes top and bottom
HEIGHT, PITCH, WIN = 2.0, 1.52, (1.30, 0.98)
hy = HEIGHT / 2 - 0.2
holes = [rrect((k + 0.5) * PITCH / 4, sy * hy, 0.2, 0.15, 0.035) for sy in (-1, 1) for k in range(-8, 8)]
windows = [rrect(j * PITCH, 0, WIN[0], WIN[1], 0.06) for j in (-1, 0, 1)]
shape("Film", [rrect(0, 0, 4.6, HEIGHT, 0)] + windows + holes, white, z=0.0, extrude=0.045)

# the ghost in the middle frame, raised above the film
S = 1.15
shape("Ghost", [ghost_outline(0, 0, 0.5 * S, 0.7 * S)], white, z=0.15, extrude=0.12)
face_z = 0.15 + 0.12 + 0.002
for sx in (-1, 1):
    shape("Eye", [ellipse(sx * 0.085 * S, 0.06 * S, 0.042 * S, 0.062 * S)], ink, z=face_z, extrude=0)
shape("Mouth", [ellipse(0, -0.065 * S, 0.03 * S, 0.024 * S)], ink, z=face_z, extrude=0)

scene.cycles.samples = 512
bpy.ops.outliner.orphans_purge(do_recursive=True)   # drop scalencrop's unused curves/material copies
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
print("saved", out)
