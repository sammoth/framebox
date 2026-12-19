"""Shared helpers for parity tests: the PyTorch reference model (CPU, float32) and
utilities to compare MLX outputs against it."""
import os
import sys

import mlx.core as mx
import numpy as np
import torch

from paths import CKPT, FRAMES, GIMM  # noqa: E402,F401  (also puts python/ on sys.path)

_fails = []


def variant():
    """'r' (RAFT) or 'f' (FlowFormer), from the checkpoint's name."""
    return "r" if "gimmvfi_r_" in os.path.basename(CKPT) else "f"


def load_torch_gimm():
    """The PyTorch GIMM-VFI model (variant from CKPT) on CPU (float32), as src/video_Nx.py builds it."""
    cwd = os.getcwd()
    sys.path.insert(0, os.path.join(GIMM, "src"))
    os.chdir(GIMM)  # flow-estimator checkpoints are loaded relative to the repo
    try:
        from models import create_model
        from utils.setup import single_setup
        from video_Nx import default_parser
        import models.generalizable_INR.modules.fi_utils as fi
        fi.device = torch.device("cpu")
        cli = default_parser().parse_args(["-m", f"configs/gimmvfi/gimmvfi_{variant()}_arb.yaml", "-l", CKPT, "--eval"])
        model, _ = create_model(single_setup(cli, []).arch)
        model.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"], strict=True)
    finally:
        os.chdir(cwd)
    return model.eval()


def mlx_weights():
    from gimm_mlx.convert import convert_state_dict, load_torch_state_dict
    return {k: mx.array(v) for k, v in convert_state_dict(load_torch_state_dict(CKPT)).items()}


def load_sub(module, weights, prefix):
    sub = [(k[len(prefix):], v) for k, v in weights.items() if k.startswith(prefix)]
    module.load_weights(sub, strict=True)
    module.eval()
    return module


def nhwc(t):
    """torch NCHW -> numpy NHWC (other ranks unchanged)."""
    t = t.detach().float()
    return (t.permute(0, 2, 3, 1) if t.ndim == 4 else t).numpy()


def check(name, mine, ref, rtol=1e-3):
    """Pass if max abs error <= rtol * max(|ref|, 1)."""
    mine = np.array(mine)
    ref = np.asarray(ref)
    if mine.shape != ref.shape:
        print(f"FAIL {name}: shape {mine.shape} != ref {ref.shape}")
        _fails.append(name)
        return
    err = np.abs(mine - ref).max()
    scale = max(np.abs(ref).max(), 1.0)
    ok = err <= rtol * scale
    print(f"{'ok  ' if ok else 'FAIL'} {name}: shape {mine.shape} max err {err:.2e} (ref max {np.abs(ref).max():.2e})")
    if not ok:
        _fails.append(name)


def finish():
    print("\nALL MATCH" if not _fails else f"\nFAILED: {_fails}")
    sys.exit(1 if _fails else 0)
