import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # isinf: magnitude exceeds largest finite fp32 (~3.4e38); NaN fails both comparisons
    res = (x > 1.7e308) | (x < -1.7e308)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
