import torch
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Mish(x) = x * softplus(x) = x * log1p(exp(x))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)
    sp = tl.log(1.0 + tl.exp(x))
    tl.store(Y + offs, x * sp, mask=mask)


@triton.jit
def _hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # hardsigmoid(x) = clamp(0.2 * x + 0.5, 0, 1)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)
    h = 0.2 * x + 0.5
    out = tl.maximum(tl.minimum(h, 1.0), 0.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew:
    def forward(self, x):
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        mish = torch.empty_like(x, dtype=torch.float32)
        _mish_kernel[grid](x, mish, N, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty_like(mish)
        _hardsigmoid_kernel[grid](mish, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
