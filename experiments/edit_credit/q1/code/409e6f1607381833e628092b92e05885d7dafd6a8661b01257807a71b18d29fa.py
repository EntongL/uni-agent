import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(x_ptr, idx_ptr, out_ptr, n_rows, idx_dim):
    row = tl.program_id(0)
    offs = tl.arange(0, idx_dim)
    idx = tl.load(idx_ptr + offs)
    vals = tl.load(x_ptr + row * input_dim_const + idx)
    tl.store(out_ptr + row, tl.min(vals))


input_dim_const = 128


@triton.jit
def _index_select_min_kernel2(x_ptr, idx_ptr, out_ptr, n_rows, input_dim, idx_dim):
    row = tl.program_id(0)
    offs = tl.arange(0, idx_dim)
    idx = tl.load(idx_ptr + offs)
    vals = tl.load(x_ptr + row * input_dim + idx)
    tl.store(out_ptr + row, tl.min(vals))


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.input_dim = input_dim
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        grid = (x.shape[0],)
        _index_select_min_kernel2[grid](x, indices, out, x.shape[0], self.input_dim, self.index_dim)
        return out
