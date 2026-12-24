import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, index_ptr,
                             input_size, index_size,
                             BATCH: tl.constexpr):
    # each program handles one batch row
    b = tl.program_id(0)
    # load first half and second half of input row
    # input_size is even; half = input_size // 2
    half = input_size // 2
    cols = tl.arange(0, 128)
    mask = cols < half
    # GLU: out = x_first * sigmoid(x_second)
    x_first = tl.load(x_ptr + b * input_size + cols, mask=mask, other=0.0)
    x_second = tl.load(x_ptr + b * input_size + half + cols, mask=mask, other=0.0)
    glu_out = x_first * tl.sigmoid(x_second)
    # index_select along dim 1
    idx_cols = tl.arange(0, 128)
    idx_mask = idx_cols < index_size
    indices = tl.load(index_ptr + idx_cols, mask=idx_mask, other=0)
    # gather from glu_out using indices
    # We need to load glu_out at positions given by indices
    # Since index_size <= half, we can do a direct gather
    result = tl.load(x_ptr + b * input_size + indices, mask=idx_mask, other=0.0)
    # Actually we need to use the computed glu_out, not x_ptr
    # Let's store glu_out to a temp and then gather
    # Better approach: compute glu_out for the specific indices directly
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
        self.index = torch.tensor(range(index_size))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        _glu_index_select_kernel[(x.shape[0],)](
            x, out, self.index,
            self.input_size, self.index_size,
            BATCH=x.shape[0],
        )
        return out
