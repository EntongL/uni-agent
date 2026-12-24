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

    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # hardswish(y) = y * relu6(y + 3) / 6
    relu6 = tl.maximum(0.0, tl.minimum(6.0, sp + 3.0))
    out = sp * relu6 / 6.0

    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_layer):
        super().__init__()
        self.n_layer = n_layer

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_hardswish_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
