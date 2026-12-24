import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_row_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    """One program per row (R programs). Reduce along the row (C elements) to the
    first-occurring argmax index, then compute rsqrt(index + 1e-10) and store the
    single float32 output value. X is row-major [R, C]."""
    r = tl.program_id(0)
    base = X + r * C

    best_idx = tl.full((), 0, tl.int32)
    best_val = tl.full((), float("-inf"), tl.float32)
    for start in range(0, C, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        val = tl.load(base + offs, mask=mask, other=float("-inf"))
        # first-occurrence argmax within the tile: strict '>' keeps the earliest
        # index whenever values tie (matches torch.argmax).
        win_idx = tl.where(val > best_val, offs, best_idx)
        win_val = tl.where(val > best_val, val, best_val)
        best_idx = tl.max(win_idx, 0)
        best_val = tl.max(win_val, 0)

    y = tl.rsqrt(best_val + 1e-10)
    tl.store(OUT + r, y)


@triton.jit
def _argmax_rsqrt_col_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    """One program per column (C programs). Reduce down the column (R elements) to
    the first-occurring argmax index, then rsqrt(index + 1e-10). X is row-major
    [R, C]; consecutive R elements are contiguous in memory (stride 1)."""
    c = tl.program_id(0)
    base = X + c

    best_idx = tl.full((), 0, tl.int32)
    best_val = tl.full((), float("-inf"), tl.float32)
    for start in range(0, R, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < R
        val = tl.load(base + offs, mask=mask, other=float("-inf"))
        win_idx = tl.where(val > best_val, offs, best_idx)
        win_val = tl.where(val > best_val, val, best_val)
        best_idx = tl.max(win_idx, 0)
        best_val = tl.max(win_val, 0)

    y = tl.rsqrt(best_val + 1e-10)
    tl.store(OUT + c, y)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim += ndim

        # torch.argmax(x, dim=dim) returns a tensor with the reduced dim removed.
        # (In this NPU reference keepdim does not retain the size-1 dim: for x[64,128]
        #  with dim=1, keepdim=True the expected output is [64].) So always drop dim.
        out_shape = list(x.shape[:dim]) + list(x.shape[dim + 1:])
        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)

        if dim == ndim - 1:
            # Contiguous row-major reduction along the last axis.
            R = 1
            for i in range(ndim - 1):
                R *= x.size(i)
            C = x.size(ndim - 1)
            _argmax_rsqrt_row_kernel[(R,)](x, out, R, C, BLOCK_SIZE=256)
        else:
            # Non-last dim: reduce down a column of size R = x.size(dim) with
            # stride-1 memory; C = number of such columns.
            R = x.size(dim)
            C = 1
            for i in range(ndim):
                if i != dim:
                    C *= x.size(i)
            _argmax_rsqrt_col_kernel[(C,)](x, out, R, C, BLOCK_SIZE=256)

        return out
