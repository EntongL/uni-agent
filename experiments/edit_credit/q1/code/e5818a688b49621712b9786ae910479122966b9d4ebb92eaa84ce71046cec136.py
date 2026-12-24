import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, index_ptr,
                             input_size, index_size):
    b = tl.program_id(0)
    half = input_size // 2
    idx_cols = tl.arange(0, 128)
    idx_mask = idx_cols < index_size
    idx_vals = tl.load(index_ptr + idx_cols, mask=idx_mask, other=0)
    x_f = tl.load(x_ptr + b * input_size + idx_vals, mask=idx_mask, other=0.0)
    x_s = tl.load(x_ptr + b * input_size + half + idx_vals, mask=idx_mask, other=0.0)
    result = x_f * tl.sigmoid(x_s)
    tl.store(out_ptr + b * index_size + idx_cols, result, mask=idx_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        index = torch.arange(self.index_size, device=x.device)
        _glu_index_select_kernel[(x.shape[0],)](
            x, out, index,
            self.input_size, self.index_size,
        )
        return out
