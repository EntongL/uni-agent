import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(x_ptr, indices_ptr, out_ptr, num_rows, num_indices,
                             x_stride0, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_indices
    idx = tl.load(indices_ptr + cols, mask=mask, other=0)
    vals = tl.load(x_ptr + row * x_stride0 + idx, mask=mask, other=float('inf'))
    result = tl.min(vals)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        num_rows = x.shape[0]
        num_indices = indices.shape[0]
        out = torch.empty(num_rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(num_indices)
        _index_select_min_kernel[(num_rows,)](
            x, indices, out, num_rows, num_indices, x.stride(0),
            BLOCK=BLOCK,
        )
        return out
