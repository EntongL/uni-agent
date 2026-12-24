import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x)
    # tanh via exp form: tanh(e) = (exp(2e) - 1) / (exp(2e) + 1)
    two_e = 2.0 * e
    ex = tl.exp(two_e)
    y = (ex - 1.0) / (ex + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
