import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, p, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # Load the row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # Compute p-norm along dim=1
    # For p=2: norm = sqrt(sum(x^2))
    # General: norm = (sum(|x|^p))^(1/p)
    abs_x = tl.abs(x)
    norm = tl.sum(tl.pow(abs_x, p)) ** (1.0 / p)
    # Normalize
    x_norm = x / norm
    # Argmin along dim=1
    min_val = tl.min(x_norm, axis=0)
    # Find index of first occurrence of min
    # Use where to get indices where x_norm == min_val, then take min index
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
        # Next power of 2 for BLOCK_N
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, self.p, BLOCK_N=BLOCK_N)
        return out
