#!/bin/zsh
# Renders assets/icon.blend (Cycles, 1024², full bleed) to assets/icon-render.png.
# BLENDER overrides the Blender binary. Then scripts/generate-app-icon.sh makes AppIcon.icns.
set -euo pipefail
ROOT="${0:A:h:h}"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
"$BLENDER" -b "$ROOT/assets/icon.blend" --python-expr "
import bpy
bpy.context.scene.render.filepath = r'$ROOT/assets/icon-render.png'
bpy.ops.render.render(write_still=True)
" | grep -E "Saved|Error" || true
[[ -f "$ROOT/assets/icon-render.png" ]] || { print "render failed"; exit 1; }
