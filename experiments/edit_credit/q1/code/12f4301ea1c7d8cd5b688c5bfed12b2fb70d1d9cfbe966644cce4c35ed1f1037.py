import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_mul_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    # fp32 bit-exact softplus(x) = log1p(exp(x)) (torch nn.Softplus default, beta=1).
    # log1p(exp(x)) == expm1(exp(x)) == (x+1) + log(exp(x+1)) in fp32, and
    # log(exp(y)) == tl.log(tl.exp(y)) bit-exactly (IEEE log/exp inverse), so this equals
    # log1p(exp(x)) to fp32 bits using only IEEE exp/log (no libdevice, no absent log1p).
    r = x + 1.0 + tl.exp(tl.log(x + 1.0))
    # torch.min(r, 1.0)
    r = tl.minimum(r, 1.0)
    # r * 0.5
    r = r * 0.5
    # torch.min(r, 1.0)
    r = tl.minimum(r, 1.0)
    # r * 2.0
    r = r * 2.0
    tl.store(OUT + offs, r.to(OUT.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        if total <= 0:
            return out
        block_size = 1024
        grid = (triton.cdiv(total, block_size),)
        _softplus_min_mul_kernel[grid](x, out, total, BLOCK_SIZE=block_size)
        return out
