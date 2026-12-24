import torch
import torch.nn as nn
import triton
import triton.language as tl


# atan(v) for v in [0, 1], accurate to ~1e-8 via one half-angle reduction
# (maps v -> w in [0, 0.4142]) followed by a truncated Taylor series in w^2.
@triton.jit
def _atan_unit(v):
    # w = v / (1 + sqrt(1 + v^2))  in [0, 0.4142];  atan(v) = 2 * atan(w)
    vv = v * v
    w = v / (1.0 + tl.sqrt(1.0 + vv))
    t = w * w
    # atan(w) = w * (1 - t/3 + t^2/5 - t^3/7 + ... )  (Horner in t)
    r = 1.0 / 17.0
    r = -1.0 / 15.0 + t * r
    r = 1.0 / 13.0 + t * r
    r = -1.0 / 11.0 + t * r
    r = 1.0 / 9.0 + t * r
    r = -1.0 / 7.0 + t * r
    r = 1.0 / 5.0 + t * r
    r = -1.0 / 3.0 + t * r
    atanw = w * (1.0 + t * r)
    return 2.0 * atanw


@triton.jit
def _acos_relu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    PI: tl.constexpr = 3.141592653589793
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)

    pos = x >= 0.0
    # argument to _atan_unit, kept in [0,1]; clamp denominators so the
    # (unused) opposite branch never forms inf/nan.
    s_pos = tl.sqrt((1.0 - x) / tl.maximum(1.0 + x, 1e-30))   # x>=0 branch
    s_neg = tl.sqrt((1.0 + x) / tl.maximum(1.0 - x, 1e-30))   # x<0  branch
    s = tl.where(pos, s_pos, s_neg)

    a = _atan_unit(s)
    # x>=0: acos = 2*atan(s) ;  x<0: acos = pi - 2*atan(s)
    ac = tl.where(pos, 2.0 * a, PI - 2.0 * a)
    y = tl.maximum(ac, 0.0)
    tl.store(OUT + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_relu_kernel[(grid,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
