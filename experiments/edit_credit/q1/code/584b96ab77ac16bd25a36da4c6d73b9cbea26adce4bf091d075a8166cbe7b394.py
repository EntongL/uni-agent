import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld


# Operator under study:
#   torch.triu(torch.acos(x))     x: (B, W, H) fp32
# acos runs in fp32 then triu zero-masks rows with i>j on the last 2D dim.
# One fused Triton kernel: a per-(row,col) libdevice fp32 acos (identical libm
# scalar as eager's CUDA elementwise path) gated by the single predicate i<=j.
# Each program owns exactly one contiguous MxM block of a matrix (W==H here),
# so no block ever spans two matrices -> zero cross-matrix load/store.
# Grid = B * (W/M) * (H/M) (well below the 65535 coreDim ceiling).


@triton.jit
def _k_acos_triu_2d(X, Y, B, W, H, M: tl.constexpr):
    b = tl.program_id(0)
    br = tl.program_id(1)
    bc = tl.program_id(2)
    rows = br * M + tl.arange(0, M)[:, None]
    cols = bc * M + tl.arange(0, M)[None, :]
    ptr = X + b * (W * H) + rows * H + cols
    a = tl.load(ptr)
    v = tld.acos(a)
    tl.store(Y + b * (W * H) + rows * H + cols, tl.where(rows <= cols, v, 0.0))


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, W, H = x.shape
        y = torch.empty_like(x)
        M = 64
        if W % M != 0 or H % M != 0:
            M = max(1, min(W, H))
            while M > 1 and (W % M != 0 or H % M != 0):
                M -= 1
        grid = (B, W // M, H // M)
        _k_acos_triu_2d[grid](x, y, B, W, H, M=M)
        return y
