import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # L2 normalize along dim=1
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    # avoid div by zero
    norm = tl.where(norm == 0, 1.0, norm)
    x_norm = x / norm
    # argmin along dim=1
    min_val = tl.min(x_norm, axis=0)
    # find index of first occurrence of min
    # use where to get indices where x_norm == min_val, take min index
    eq = (x_norm == min_val) & mask
    idx = tl.where(eq, cols, N)
    result = tl.min(idx, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        N = x.shape[1]
        # next power of 2 for block size
        BLOCK_N = 128
        if N > BLOCK_N:
            # find next power of 2
            BLOCK_N = 1
            while BLOCK_N < N:
                BLOCK_N *= 2
        _normalize_argmin_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
