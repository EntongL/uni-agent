import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # Mish: x * tanh(softplus(x)), softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # tanh(y) = 1 - 2 / (exp(2y) + 1)  (stable; -> 1.0 as y -> +inf)
    tanh_sp = 1.0 - 2.0 / (tl.exp(2.0 * sp) + 1.0)
    mish = x * tanh_sp
    # Reference: x = mish(x) / 2.0 ; x = F.hardsigmoid(x)
    # F.hardsigmoid = clamp(x / 6 + 1/2, 0, 1)
    ys = mish * 0.5
    hs = ys / 6.0 + 0.5
    out = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
