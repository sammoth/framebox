"""Export reference tensors from the (PyTorch-verified) Python MLX port, for checking
the Swift port stage by stage. Writes Fixtures/{small,real}.safetensors (run from the repo)."""
import os
import sys

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FIXTURES, FRAMES, WEIGHTS  # noqa: E402
from gimm_mlx import ops  # noqa: E402
from gimm_mlx.gimm import GIMMVFI_R, BidirCorr, load_model  # noqa: E402

OUT = FIXTURES
os.makedirs(OUT, exist_ok=True)
m = load_model(WEIGHTS)
ff = m.flow_estimator


def padded(a):
    H, W = a.shape[1:3]
    ph, pw = (-H) % 32, (-W) % 32
    return mx.pad(mx.array(a), ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")


def load(n, size=None):
    im = Image.open(os.path.join(FRAMES, f"{n}.png")).convert("RGB")
    if size:
        im = im.resize(size, Image.BICUBIC)
    return padded(np.array(im)[None].astype(np.float32) / 255)


def export(name, img0, img1, ds, ts, stages):
    d = {"img0": img0, "img1": img1, "ds": mx.array([ds]), "ts": mx.array(ts)}
    i0, i1 = (ops.resize(img0, ds), ops.resize(img1, ds)) if ds != 1.0 else (img0, img1)
    if stages:
        ctx, cfeat, feat = ff.encode_image(2 * mx.concatenate([i0, i1]) - 1)
        if isinstance(m, GIMMVFI_R):  # RAFT: cnet output + synthesis-side projected features
            cfeat, pfeat = m.project_feats(cfeat), m.project_fmap(feat)
            d.update(context=ctx, cfeat0=cfeat[0], cfeat1=cfeat[1], feat=feat, pfeat=pfeat)
        else:
            B, H1, W1, C = feat.shape
            corr = (feat.reshape(B, H1 * W1, C) @ feat[::-1].reshape(B, H1 * W1, C).transpose(0, 2, 1))
            corr = corr.reshape(B * H1 * W1, H1, W1)
            mem = ff.memory_encoder.cost_perceiver_encoder(corr[..., None], (H1, W1), ctx)
            d.update(context=ctx, cfeat0=cfeat[0], cfeat1=cfeat[1], feat=feat, cost_memory=mem)
    p = m.prepare(img0, img1, ds)
    d.update(f01=p["f01"], f10=p["f10"])
    H, W = img0.shape[1:3]
    for t in ts:
        tag = f"{t:g}".replace(".", "_")
        if stages:
            d[f"flow_t_{tag}"] = m.motion(p["f01"], p["f10"], t, (int(H * ds), int(W * ds)))
        d[f"frame_{tag}"] = m.interpolate(p, t)
    mx.eval(d)
    path = os.path.join(OUT, f"{name}.safetensors")
    mx.save_safetensors(path, d)
    print(f"{path}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in d.items()))


export("small", load("f01", (384, 352)), load("f03", (384, 352)), 0.5, [0.5, 0.25], stages=True)
export("real", load("f01"), load("f03"), 0.25, [0.5], stages=False)
