import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference Model.forward:
#     x = x.view(x.size(0), -1);  return torch.sum(x, dim=1)     # out shape [M]
# Row-wise sum over the flattened feature axis. The reference also constructs an
# nn.Linear that forward never reads; we keep module-graph parity but do real math here.
#
# Kernel design (NPU/Ascend-safe, deterministic, no atomics, no data-dep control flow):
#   grid = (M,) -- one program per output row. Each program walks its row in fixed
#   KB-wide vector tiles, fp32-accumulating lane-wise, then tl.sum()s to a scalar store.
#   KB is a fixed launch-time constexpr; the in-kernel tl.range loop + tail mask make it
#   correct for any feature extent F. No host-side loops / min() / max() in this file.

_KB_VEC = 1024   # fixed vector-tile width (power of two); masked loop generalizes to any F


@triton.jit
def _k_rowsum_vecloop(
    X,                       # *fpX  contiguous logical [M, F] (row-major), stride0 == F
    OUT,                     # *fpO  [M]
    F,                       # int   feature extent (runtime scalar; only feeds the loop bound/mask)
    KB_C: tl.constexpr,      # vector tile width (power of two)
):
    m = tl.program_id(0)
    row_ptr = X + m.to(tl.int64) * F
    accv = tl.zeros((KB_C,), dtype=tl.float32)
    lane = tl.arange(0, KB_C)
    for fb in tl.range(0, F, KB_C):
        off = fb + lane
        v = tl.load(row_ptr + off, mask=(off < F), other=0.0).to(tl.float32)
        accv += v
    s = tl.sum(accv)
    tl.store(OUT + m, s.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        # Parity with the reference constructor; forward never invokes this Linear.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        xf = x.contiguous()
        M = xf.size(0)
        F = xf.numel() // M
        out = torch.empty((M,), device=x.device, dtype=xf.dtype)
        _k_rowsum_vecloop[(M,)](xf, out, F, KB_C=_KB_VEC)
        return out
