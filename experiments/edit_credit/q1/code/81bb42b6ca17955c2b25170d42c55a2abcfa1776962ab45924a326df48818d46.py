import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_hardswish_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # F.softplus(x) = log1p(exp(x))
    # stable form: x + log1p(exp(-x)) = max(x, 0) + log1p(exp(-|x|))
    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))

    # F.hardswish(x) = x * clamp(x + 3, 0, 6) / 6
    hs = sp * tl.minimum(tl.maximum(sp + 3.0, 0.0), 6.0) / 6.0

    tl.store(out_ptr + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_hardswish_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
