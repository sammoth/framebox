# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""Inference-speed rewrites applied after loading weights. Mathematically identical.

MLX's convolution is much slower for some channel counts (e.g. 273 input channels:
34 ms vs 14 ms for 288 on an M4 Max). We zero-pad those layers' weights to faster
sizes (measured per layer; see PAD below), pad their input channels with zeros and
slice the extra output channels off. Also fuses the decoder GRU's z and r gate
convolutions, which read the same input, into one convolution.
"""
import mlx.core as mx
import mlx.nn as nn

# module path -> (input channels to pad to, output channels to pad to); None = keep
PAD = {
    "amt_final_decoder.convblock.0.0": (288, None),            # 273 -> 288
    "amt_comb_block.0": (16, 32),                              # 9 -> 16, 18 -> 32 (full-res 7x7)
    "amt_comb_block.2": (32, None),                            # 18 -> 32 (full-res 7x7)
    "amt_init_decoder.convblock.4": (None, 160),               # 133 -> 160
    "amt_update4_low.convc1": (656, None),                     # 648 -> 656
    "amt_update4_high.convc1": (656, None),
    "amt_update4_low.conv": (None, 192),                       # 188 -> 192
    "amt_update4_high.conv": (None, 192),
    "flow_estimator.memory_decoder.update_block.encoder.convc1": (160, None),  # 145 -> 160
    "flow_estimator.memory_decoder.update_block.encoder.conv": (None, 128),    # 126 -> 128
    "flow_estimator.update_block.encoder.conv": (None, 128),                   # R (RAFT): 126 -> 128
}


class PadConv2d(nn.Module):
    """A Conv2d whose weight was zero-padded; pads its input, slices its output."""

    def __init__(self, conv: nn.Conv2d, cin_to=None, cout_to=None):
        super().__init__()
        w = conv.weight
        cout, kh, kw, cin = w.shape
        self.cin, self.cout = cin, cout
        self.cin_to, self.cout_to = cin_to or cin, cout_to or cout
        w = mx.pad(w, ((0, self.cout_to - cout), (0, 0), (0, 0), (0, self.cin_to - cin)))
        self.weight = w
        if "bias" in conv:
            self.bias = mx.pad(conv.bias, (0, self.cout_to - cout))
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups

    def __call__(self, x):
        if self.cin_to > self.cin:
            x = mx.pad(x, ((0, 0), (0, 0), (0, 0), (0, self.cin_to - self.cin)))
        y = mx.conv2d(x, self.weight, self.stride, self.padding, self.dilation, self.groups)
        if "bias" in self:
            y = y + self.bias
        return y[..., : self.cout] if self.cout_to > self.cout else y


def _exists(root, path):
    try:
        parent, key = _resolve(root, path)
        return (key < len(parent)) if isinstance(parent, list) else key in parent
    except (AttributeError, KeyError, IndexError):
        return False


def _resolve(root, path):
    """-> (parent container, key) for a dotted module path (lists use integer keys)."""
    parts = path.split(".")
    obj = root
    for p in parts[:-1]:
        obj = obj[int(p)] if isinstance(obj, list) else getattr(obj, p)
    last = parts[-1]
    return obj, (int(last) if isinstance(obj, list) else last)


def pad_convs(model, table=PAD):
    for path, (cin_to, cout_to) in table.items():
        if path.startswith("flow_estimator.") and not _exists(model, path):
            continue  # FlowFormer-only entry on an R model
        parent, key = _resolve(model, path)
        conv = parent[key] if isinstance(parent, list) else getattr(parent, key)
        assert isinstance(conv, nn.Conv2d), (path, type(conv))
        new = PadConv2d(conv, cin_to, cout_to)
        if isinstance(parent, list):
            parent[key] = new
        else:
            setattr(parent, key, new)


def fuse_gru(gru):
    """SepConvGRU: convz{k} and convr{k} share their input -> one conv with 2x outputs."""
    for k in ("1", "2"):
        z, r = getattr(gru, "convz" + k), getattr(gru, "convr" + k)
        fused = nn.Conv2d(1, 1, 1)  # placeholder, replaced below
        fused.weight = mx.concatenate([z.weight, r.weight], axis=0)
        fused.bias = mx.concatenate([z.bias, r.bias], axis=0)
        fused.stride, fused.padding = z.stride, z.padding
        fused.dilation, fused.groups = z.dilation, z.groups
        setattr(gru, "convzr" + k, fused)
    gru.fused = True


def optimize(model):
    pad_convs(model)
    fe = model.flow_estimator
    fuse_gru(fe.update_block.gru if "update_block" in fe else fe.memory_decoder.update_block.gru)
    mx.eval(model.parameters())
    return model
