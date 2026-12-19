"""End-to-end parity: MLX GIMM-VFI (F or R, from the checkpoint) vs the PyTorch model (CPU float32)."""
import os

import mlx.core as mx
import numpy as np
import torch
from PIL import Image

import ref
from gimm_mlx.gimm import GIMMVFI_F, GIMMVFI_R

tm = ref.load_torch_gimm()
mm = GIMMVFI_R() if ref.variant() == "r" else GIMMVFI_F()
print(f"variant {ref.variant().upper()}: {os.path.basename(ref.CKPT)}")
mm.load_weights(list(ref.mlx_weights().items()), strict=True)
mm.eval()
print("MLX model: all weights loaded (strict)")
from gimm_mlx.fast import optimize  # noqa: E402

optimize(mm)  # test the optimised model (padding, fused GRU, kernels, compile)


def load(p, size):
    return np.array(Image.open(p).convert("RGB").resize(size, Image.BICUBIC)).astype(np.float32)[None] / 255


test = ref.FRAMES
for size, ds in [((256, 224), 1.0), ((384, 352), 0.5)]:   # multiples of 32, like InputPadder
    a, b = load(f"{test}/f01.png", size), load(f"{test}/f03.png", size)
    xs = torch.cat([torch.from_numpy(a).permute(0, 3, 1, 2)[:, :, None], torch.from_numpy(b).permute(0, 3, 1, 2)[:, :, None]], 2)
    p = mm.prepare(mx.array(a), mx.array(b), ds_factor=ds)
    for t in (0.5, 0.25):
        coord = [(tm.sample_coord_input(1, xs.shape[-2:], [t], device="cpu", upsample_ratio=ds), None)]
        with torch.no_grad():
            out = tm(xs, coord, t=[torch.full((1,), t)], ds_factor=ds)
        tag = f"{size[0]}x{size[1]} ds={ds} t={t}"
        if t == 0.5:
            rf = out["raft_flow"]  # (B, 2, 2, h, w): [flow01, flow10]
            ref.check(f"flow01 {tag}", p["f01"], ref.nhwc(rf[:, :, 0]))
            ref.check(f"flow10 {tag}", p["f10"], ref.nhwc(rf[:, :, 1]))
        H, W = size[1], size[0]
        flow_t = mm.motion(p["f01"], p["f10"], t, (int(H * ds), int(W * ds)))
        ref.check(f"GIMM motion {tag}", flow_t, ref.nhwc(out["flowt"][0][None]))
        img = mm.interpolate(p, t)
        ref.check(f"frame {tag}", img, ref.nhwc(out["imgt_pred"][0]), rtol=2e-3)
        print(f"   frame PSNR(mlx vs torch) = {10 * np.log10(1 / np.mean((np.array(img) - ref.nhwc(out['imgt_pred'][0])) ** 2)):.1f} dB")
ref.finish()
