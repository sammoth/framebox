# Third-party code and models

Framebox contains ports (to MLX in Python and Swift) of code from the projects below, and uses
their pretrained weights. Each project's own license applies to the parts derived from it; the
rest of Framebox is MIT (see LICENSE, which lists the files under GIMM-VFI's S-Lab license).

No weights or binaries are distributed with Framebox: `make weights` downloads them from their
authors onto the user's machine, where their licences apply to the user's own use.

| Component | Upstream | License |
|---|---|---|
| GIMM-VFI model, architecture and weights (`gimmvfi_f_arb_lpips`, `gimmvfi_r_arb_lpips`) | https://github.com/GSeanCDAT/GIMM-VFI | S-Lab License 1.0: **non-commercial use only** ([text](LICENSES/GIMM-VFI-S-Lab-1.0.txt)) |
| FlowFormer (motion estimator used by GIMM-VFI-F) | https://github.com/drinkingcoder/FlowFormer-Official | Apache-2.0 |
| RAFT (motion estimator used by GIMM-VFI-R; correlation pyramid / lookup design) | https://github.com/princeton-vl/RAFT | BSD-3-Clause |
| Twins-SVT encoder (via timm) | https://github.com/huggingface/pytorch-image-models | Apache-2.0 |
| AMT (frame synthesis decoders, as used in GIMM-VFI) | https://github.com/MCG-NKU/AMT | see upstream |
| Generalizable INR (coordinate network, as used in GIMM-VFI) | https://github.com/kakaobrain/ginr-ipc | see upstream |
| Softmax splatting (forward warping; reimplemented, not copied) | https://github.com/sniklaus/softmax-splatting | see upstream |
| MLX / mlx-swift | https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-swift | MIT |

`python/reference/gimm-vfi.patch` modifies GIMM-VFI's own code (it is applied to a download of the
upstream repository by `scripts/fetch-reference.sh`, which is only used for testing).

At runtime Framebox uses a user-installed ffmpeg (Homebrew `ffmpeg-full` recommended, for the
Rubber Band audio filter); it is not distributed with Framebox.
