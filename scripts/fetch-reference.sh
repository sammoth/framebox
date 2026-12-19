#!/bin/zsh
# Sets up the PyTorch reference implementation for the parity tests: GIMM-VFI at a pinned commit in
# third_party/GIMM-VFI, with python/reference/gimm-vfi.patch applied (runs without CUDA/cupy on
# newer Python and timm), plus the flow-network checkpoints its constructors load (the GIMM-VFI
# checkpoints carry fine-tuned copies, so these only need to exist) and the dev Python requirements.
set -euo pipefail
ROOT="${0:A:h:h}"
COMMIT="dbc56449994a3c2e045d46fd46bed570239913f8"
DEST="$ROOT/third_party/GIMM-VFI"
HF="https://huggingface.co/GSean/GIMM-VFI/resolve/main"
typeset -A SHA256=(
    flowformer_sintel.pth a7ae0cf958312bea17a0b01fe95b34a4fe3ff0c937d0dee3afeec872bd506ac8
    raft-things.pth       fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1
)

if [[ ! -d "$DEST/src" ]]; then
    mkdir -p "$DEST"
    curl -fsSL "https://codeload.github.com/GSeanCDAT/GIMM-VFI/tar.gz/$COMMIT" | tar xz -C "$DEST" --strip-components=1
    (cd "$DEST" && patch -p1 -s < "$ROOT/python/reference/gimm-vfi.patch")
fi

"$ROOT/scripts/fetch-weights.sh"     # the GIMM-VFI checkpoints the tests compare against
mkdir -p "$DEST/pretrained_ckpt"
print "GIMM-VFI's code and flow checkpoints: S-Lab License 1.0, non-commercial use only (testing only)."
for NAME in ${(k)SHA256}; do
    F="$DEST/pretrained_ckpt/$NAME"
    if [[ ! -f "$F" ]] || [[ "$(shasum -a 256 "$F" | cut -d' ' -f1)" != "${SHA256[$NAME]}" ]]; then
        curl -fL --progress-bar -o "$F" "$HF/$NAME"
    fi
    [[ "$(shasum -a 256 "$F" | cut -d' ' -f1)" == "${SHA256[$NAME]}" ]] || { print "checksum mismatch for $F"; exit 1; }
done

"$ROOT/scripts/python-env.sh" dev
print "Reference ready: $DEST"
