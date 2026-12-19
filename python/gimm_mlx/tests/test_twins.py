"""Parity: MLX Twins (2 stages) vs FlowFormer's context encoder in PyTorch."""
import mlx.core as mx
import numpy as np
import torch

import ref
from gimm_mlx.twins import TwinsWrapper

tm = ref.load_torch_gimm()
W = ref.mlx_weights()
enc = ref.load_sub(TwinsWrapper(), W, "flow_estimator.context_encoder.")

rng = np.random.default_rng(0)
for H, Wd in [(136, 200), (120, 168)]:  # not multiples of the 7-token windows
    img = (rng.random((1, 3, H, Wd)).astype(np.float32) * 2 - 1)
    with torch.no_grad():
        t_out, t_feats = tm.flow_estimator.context_encoder(torch.from_numpy(img), return_feat=True)
    m_out, m_feats = enc(mx.array(img.transpose(0, 2, 3, 1)))
    ref.check(f"twins out {H}x{Wd}", m_out, ref.nhwc(t_out))
    for i, (a, b) in enumerate(zip(m_feats, t_feats)):
        ref.check(f"twins feat{i} {H}x{Wd}", a, ref.nhwc(b))
ref.finish()
