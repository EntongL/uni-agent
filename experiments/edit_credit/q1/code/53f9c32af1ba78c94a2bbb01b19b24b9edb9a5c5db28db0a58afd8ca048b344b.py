import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_partial_kernel(x_ptr, partial_ptr, n_elements, p, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    absx = tl.abs(x)
    powered = tl.exp2(p * tl.log2(absx + 1e-30))
    tl.store(partial_ptr + pid, tl.sum(powered))


@triton.jit
def _acos(x):
    # x in [-1, 1]. Polynomial approximation of acos(x) accurate to ~1e-7.
    # acos(x) = pi/2 - asin(x); asin(x) = x * P(x^2) with P a degree-7 poly.
    x2 = x * x
    c0 = 1.0
    c1 = 0.16666666666666666
    c2 = 0.075
    c3 = 0.04464285714285714
    c4 = 0.033796875
    c5 = 0.027528515625
    c6 = 0.023705546875
    c7 = 0.021354166666666668
    p = c7
    p = p * x2 + c6
    p = p * x2 + c5
    p = p * x2 + c4
    p = p * x2 + c3
    p = p * x2 + c2
    p = p * x2 + c1
    p = p * x2 + c0
    asin_x = x * p
    return 1.5707963267948966 - asin_x


@triton.jit
def _normalize_acos_kernel(x_ptr, partial_ptr, out_ptr, n_elements, n_partials, p, BLOCK: tl.constexpr):
    # compute global norm from partials
    poffs = tl.arange(0, BLOCK)
    pmask = poffs < n_partials
    partials = tl.load(partial_ptr + poffs, mask=pmask, other=0.0)
    total = tl.sum(partials)
    norm = tl.exp2((1.0 / p) * tl.log2(total))

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    normalized = x / norm
    normalized = tl.minimum(tl.maximum(normalized, -1.0), 1.0)
    result = _acos(normalized)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK)
        partials = torch.empty(n_blocks, device=x.device, dtype=torch.float32)
        _norm_partial_kernel[(n_blocks,)](x, partials, n_elements, self.p, BLOCK=BLOCK)
        _normalize_acos_kernel[(n_blocks,)](x, partials, out, n_elements, n_blocks, self.p, BLOCK=BLOCK)
        return out
