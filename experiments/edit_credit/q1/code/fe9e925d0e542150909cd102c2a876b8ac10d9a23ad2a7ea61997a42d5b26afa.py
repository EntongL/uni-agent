import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cumsum_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    c = tl.cumsum(e, axis=0)
    tl.store(Out + row * N + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        grid = (rows,)
        _softmax_cumsum_kernel[grid](x, out, cols, BLOCK_N=cols)
        return out
