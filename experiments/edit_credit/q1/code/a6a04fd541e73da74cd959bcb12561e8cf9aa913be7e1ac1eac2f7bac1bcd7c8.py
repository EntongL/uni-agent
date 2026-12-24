import torch
import triton
import triton.language as tl


@triton.jit
def _atan2_nonneg_y(y, x):
    # y >= 0. atan2(y, x) in [0, pi]
    # use stable form: for x>=0 atan(y/x); for x<0 atan(y/x)+pi
    # handle x==0 -> pi/2
    zero = 0.0
    pos = tl.where(x > 0.0, 1.0, 0.0)
    neg = tl.where(x < 0.0, 1.0, 0.0)
    zro = tl.where(x == 0.0, 1.0, 0.0)
    # ratio safe: when x==0 we pick a dummy 1 to avoid div0 (masked out)
    xr = tl.where(x == 0.0, 1.0, x)
    ratio = y / xr
    a = tl.math.atan(ratio)  # in (-pi/2, pi/2), here [0, pi/2) since ratio>=0
    a_neg = tl.where(x < 0.0, a + tl.constexpr(3.14159265358979323846), a)
    val = tl.where(x == 0.0, tl.constexpr(1.57079632679489661923), a_neg)
    return val


@triton.jit
def _acos_clamp_min_kernel(X, OUT, MINV, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # clamp input to [-1,1] to keep acos domain valid
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one_minus = tl.sqrt(tl.maximum(1.0 - xc * xc, 0.0))
    y = _atan2_nonneg_y(one_minus, xc)
    y = tl.maximum(y, MINV)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        x_contig = x.contiguous()
        total = x_contig.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x_contig, out, float(self.min_value), total, BLOCK_SIZE=BLOCK_SIZE)
        return out
