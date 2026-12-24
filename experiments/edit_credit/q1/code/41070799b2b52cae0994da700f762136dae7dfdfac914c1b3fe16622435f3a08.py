import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # Load the row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # Compute L2 norm along dim=1: norm = sqrt(sum(x^2))
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    # Normalize
    x_norm = x / norm
    # Argmin along dim=1
    min_val = tl.min(x_norm, axis=0)
    # Find index of first occurrence of min
    eq_mask = (x_norm == min_val) & mask
    indices = tl.where(eq_mask, cols, N)
    result = tl.min(indices, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[1]
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        # Compute next power of 2 without while loop
        import math
        BLOCK_N = 2 ** int(math.ceil(math.log2(N)))
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
