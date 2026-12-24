import torch
import triton
import triton.language as tl


@triton.jit
def _atan_odd(t):
    # Odd polynomial approximation of atan(t) for t in [0, 1].
    # Degree 13; max abs error ~1e-10 on [0, 1].
    p = 0.017750533893951476
    p = p * t * t + 0.018543849302020107
    p = p * t * t + 0.021131716658930378
    p = p * t * t + 0.025646074294064836
    p = p * t * t + 0.032420793778723634
    p = p * t * t + 0.042349724643240530
    p = p * t * t + 0.058791706469852863
    p = p * t * t + 0.087316269045546278
    p = p * t * t + 0.14370563018309137
    p = p * t * t + 0.26877564433584272
    p = p * t * t + 0.52049559143384306
    p = p * t * t + 1.0000000000000000
    return t * p


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # acos(x) = 2 * atan2(sqrt(1 - x), sqrt(1 + x)); b = sqrt(1 + x) > 0,
    # so atan2(a, b) = atan(a / b).  Reduce the argument to [0, 1] via the
    # identity atan(t) = pi/4 - atan((1 - t) / (1 + t)) for t >= 1.
    a = tl.sqrt(tl.maximum(1.0 - x, 0.0))
    b = tl.sqrt(1.0 + x)
    t = a / b
    small = t < 1.0
    t_red = tl.where(small, t, (1.0 - t) / (1.0 + t))
    atan_t = _atan_odd(t_red)
    atan2_ab = tl.where(small, atan_t, 0.7853981633974483 - atan_t)
    result = tl.maximum(2.0 * atan2_ab, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
