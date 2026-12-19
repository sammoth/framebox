#!/bin/zsh
# Builds dist/Framebox.app (release, ad-hoc signed unless CODESIGN_IDENTITY is set).
# Uses xcodebuild (plain `swift build` can't compile MLX's Metal shaders).
set -euo pipefail

ROOT="${0:A:h:h}"
OUTPUT="${APP_OUTPUT:-$ROOT/dist/Framebox.app}"
IDENTITY="${CODESIGN_IDENTITY:--}"
# Both models ship: F (FlowFormer) and R (RAFT), each the LPIPS fine-tune
WEIGHTS=("$ROOT/weights/gimmvfi_f_arb_lpips.safetensors" "$ROOT/weights/gimmvfi_r_arb_lpips.safetensors")
for W in $WEIGHTS; do [[ -f "$W" ]] || { print "Missing $W: run scripts/fetch-weights.sh first"; exit 1; }; done
PRODUCTS="$ROOT/.dd/Build/Products/Release"

xcodebuild build -scheme Framebox -destination 'platform=macOS,arch=arm64' -configuration Release \
    -derivedDataPath "$ROOT/.dd" -clonedSourcePackagesDirPath "$ROOT/.spm" -skipPackagePluginValidation \
    | grep -E "error:|warning: .*Framebox|BUILD (SUCCEEDED|FAILED)" || true
[[ -x "$PRODUCTS/Framebox" ]] || { print "build failed"; exit 1; }

rm -rf "$OUTPUT"
mkdir -p "$OUTPUT/Contents/MacOS" "$OUTPUT/Contents/Resources"
install -m 755 "$PRODUCTS/Framebox" "$OUTPUT/Contents/MacOS/Framebox"
cp "$ROOT/Sources/Framebox/Info.plist" "$OUTPUT/Contents/Info.plist"
# MLX looks for its Metal library in ../Resources/mlx-swift_Cmlx.bundle relative to the executable
cp -R "$PRODUCTS/mlx-swift_Cmlx.bundle" "$OUTPUT/Contents/Resources/"
cp $WEIGHTS "$OUTPUT/Contents/Resources/"
if [[ ! -f "$ROOT/assets/AppIcon.icns" || "$ROOT/assets/icon-render.png" -nt "$ROOT/assets/AppIcon.icns" ]]; then
    "$ROOT/scripts/generate-app-icon.sh"
fi
cp "$ROOT/assets/AppIcon.icns" "$OUTPUT/Contents/Resources/AppIcon.icns"
plutil -lint "$OUTPUT/Contents/Info.plist" >/dev/null

codesign --force --sign "$IDENTITY" "$OUTPUT"
print "Built: $OUTPUT"
