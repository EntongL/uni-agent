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
    r = tl.abs(x) == float("inf")
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 256
        nblk = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        _isinf_kernel[(nblk,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
