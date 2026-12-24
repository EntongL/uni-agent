import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    infv = tl.full((), float("inf"), dtype=x.dtype)
    ninfv = tl.full((), float("-inf"), dtype=x.dtype)
    pos = x == infv
    neg = x == ninfv
    res = pos | neg
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach()
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if N == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
