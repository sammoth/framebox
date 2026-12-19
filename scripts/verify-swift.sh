#!/bin/zsh
# Checks the Swift port against the Python MLX port stage by stage: exports reference tensors
# (Fixtures/<model>/) from test-data/frames, builds gimm-cli and runs its verify command.
# usage: verify-swift.sh [model ...]   (default: both shipped models)
set -euo pipefail
ROOT="${0:A:h:h}"
MODELS=("$@")
(( ${#MODELS} )) || MODELS=(gimmvfi_f_arb_lpips gimmvfi_r_arb_lpips)
xcodebuild build -scheme gimm-cli -destination 'platform=macOS,arch=arm64' -configuration Release \
    -derivedDataPath "$ROOT/.dd" -clonedSourcePackagesDirPath "$ROOT/.spm" -skipPackagePluginValidation \
    | grep -E "error:|BUILD (SUCCEEDED|FAILED)" || true
for M in $MODELS; do
    print "== $M"
    (cd "$ROOT/python/gimm_mlx/tests" && GIMM_MODEL=$M ../../.venv/bin/python export_fixtures.py >/dev/null)
    "$ROOT/.dd/Build/Products/Release/gimm-cli" verify "$ROOT/Fixtures/$M" "$ROOT/weights/$M.safetensors"
done
