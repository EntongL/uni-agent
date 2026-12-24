import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(X, Indices, Out, N_ROWS, N_IDX, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx_off = tl.arange(0, BLOCK)
    idx_mask = idx_off < N_IDX
    cols = tl.load(Indices + idx_off, mask=idx_mask, other=0)
    ptr = X + row * N_COLS + cols
    vals = tl.load(ptr, mask=idx_mask, other=float('inf'))
    tl.store(Out + row, tl.min(vals, axis=0))


@triton.jit
def _index_select_min_kernel_generic(X, Indices, Out, N_ROWS, N_COLS, N_IDX, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx_off = tl.arange(0, BLOCK)
    idx_mask = idx_off < N_IDX
    cols = tl.load(Indices + idx_off, mask=idx_mask, other=0)
    ptr = X + row * N_COLS + cols
    vals = tl.load(ptr, mask=idx_mask, other=float('inf'))
    tl.store(Out + row, tl.min(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _index_select_min_kernel_generic[grid](
            x, indices, out, x.shape[0], self.input_dim, self.index_dim,
            BLOCK=32,
        )
        return out
