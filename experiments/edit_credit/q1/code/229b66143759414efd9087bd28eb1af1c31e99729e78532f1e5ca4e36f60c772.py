import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # exact gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    xg = 0.5 * x * (1.0 + tl.math.erf(x / sqrt2))
    tl.store(Out + pid, tl.sum(xg, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x = x.reshape(-1)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        partial = torch.empty(grid[0], device=x.device, dtype=x.dtype)
        _gelu_sum_kernel[grid](x, partial, N, BLOCK=BLOCK)
        return partial.sum()
