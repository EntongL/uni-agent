import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_add_kernel(X, P, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    p = tl.load(P)
    y = x + p
    y = tl.maximum(y, -1.0)
    y = tl.minimum(y, 1.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_value):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(param_value))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _hardtanh_add_kernel[grid](x, self.param, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
