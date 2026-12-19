# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""Convert a GIMM-VFI PyTorch checkpoint to MLX safetensors.

usage: python -m gimm_mlx.convert CKPT.pt OUT.safetensors

- conv weights OIHW -> OHWI (MLX layout)
- HypoNet params_dict.linear_wb{i} (fan_in+1, fan_out, last row = bias) -> folded
  into hyponet.layers.{i}.{weight,bias}; the column L2-normalisation GIMM applies
  every forward (normalize_weight=True, modulation = 1) is constant, so it is baked in
- drops tensors unused at inference (Twins stage-3 norm, GMA relative position
  embeddings, BatchNorm counters, the fixed blur kernel, RAFT's duplicate norm3 copies)
"""
import sys

import numpy as np

# downsample.1 is RAFT's norm3 registered a second time (same tensors)
DROP = ("svt.norm.", "pos_emb.", "num_batches_tracked", "g_filter", "downsample.1.")


def convert_state_dict(sd):
    out = {}
    for k, v in sd.items():
        if any(d in k for d in DROP):
            continue
        a = v.detach().float().cpu().numpy()
        if k.startswith("hyponet.params_dict.linear_wb"):
            i = int(k.rsplit("linear_wb", 1)[1])
            w, b = a[:-1], a[-1]
            w = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12)
            out[f"hyponet.layers.{i}.weight"] = np.ascontiguousarray(w.T)
            out[f"hyponet.layers.{i}.bias"] = b
            continue
        if a.ndim == 4:
            a = a.transpose(0, 2, 3, 1)
        out[k] = np.ascontiguousarray(a)
    return out


def load_torch_state_dict(path):
    import torch
    ck = torch.load(path, map_location="cpu")
    return ck.get("state_dict", ck)


def main(src, dst):
    import mlx.core as mx
    w = convert_state_dict(load_torch_state_dict(src))
    mx.save_safetensors(dst, {k: mx.array(v) for k, v in w.items()})
    print(f"wrote {len(w)} tensors -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
