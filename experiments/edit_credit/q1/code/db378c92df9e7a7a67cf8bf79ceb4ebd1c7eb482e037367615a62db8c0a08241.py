import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_fmod_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    # torch.fmod(e, 2): softmax values are in (0,1], always < 2, so fmod(e,2) == e
    out = tl.where(e < 2.0, e, e - 2.0)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        grid = (rows,)
        _softmax_fmod_kernel[grid](x, out, cols, BLOCK_N=triton.next_power_of_2(cols))
        return out
