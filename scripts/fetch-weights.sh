#!/bin/zsh
# Downloads official GIMM-VFI checkpoints and converts them to the safetensors files Framebox and
# gimm-cli load. By default the two the app ships, both fine-tuned with an LPIPS (perceptual) loss:
#   weights/gimmvfi_f_arb_lpips.safetensors  F: FlowFormer motion estimation
#   weights/gimmvfi_r_arb_lpips.safetensors  R: RAFT motion estimation
# Pass names to fetch others (gimmvfi_f_arb, gimmvfi_r_arb: the non-LPIPS originals).
# Needs PyTorch (installed into python/.venv); only needed once.
set -euo pipefail
ROOT="${0:A:h:h}"
BASE="https://huggingface.co/GSean/GIMM-VFI/resolve/main"
typeset -A SHA256=(
    gimmvfi_f_arb       e0ad627ea021b4234cd8ce33341d27abd505310b7d380e4c6cfbc8909f993a2e
    gimmvfi_f_arb_lpips f2d52a1424d857a921e56fb82d9312ec27d58bbcbd58a7c3534593b9e6157858
    gimmvfi_r_arb       1dff0ac3ca91483950eff814818115ff90cc3d16070089cc8cc3090eb3ee76f2
    gimmvfi_r_arb_lpips b33e41536850594c01551978c4b63b1acd291c60d22310fbb6a4e57ac375033f
)
DL="$ROOT/weights/download"
NAMES=("$@")
(( ${#NAMES} )) || NAMES=(gimmvfi_f_arb_lpips gimmvfi_r_arb_lpips)

mkdir -p "$DL"
print "GIMM-VFI weights come from the authors (huggingface.co/GSean/GIMM-VFI) under the S-Lab License 1.0:"
print "non-commercial use only (LICENSES/GIMM-VFI-S-Lab-1.0.txt, https://github.com/GSeanCDAT/GIMM-VFI)."
print "They are downloaded and converted on this Mac for your own use; Framebox doesn't redistribute them."
"$ROOT/scripts/python-env.sh"
for NAME in $NAMES; do
    [[ -n "${SHA256[$NAME]:-}" ]] || { print "unknown checkpoint $NAME"; exit 1; }
    PT="$DL/$NAME.pt"
    if [[ ! -f "$PT" ]] || [[ "$(shasum -a 256 "$PT" | cut -d' ' -f1)" != "${SHA256[$NAME]}" ]]; then
        print "Downloading $BASE/$NAME.pt"
        curl -fL --progress-bar -o "$PT.part" "$BASE/$NAME.pt"
        mv "$PT.part" "$PT"
    fi
    [[ "$(shasum -a 256 "$PT" | cut -d' ' -f1)" == "${SHA256[$NAME]}" ]] || { print "checksum mismatch for $PT"; exit 1; }
    (cd "$ROOT/python" && .venv/bin/python -m gimm_mlx.convert "$PT" "$ROOT/weights/$NAME.safetensors")
done
