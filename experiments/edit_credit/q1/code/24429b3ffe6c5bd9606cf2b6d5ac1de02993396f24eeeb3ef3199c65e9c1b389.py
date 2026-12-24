import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                          input_size, index_cols,
                          BLOCK_X: tl.constexpr, BLOCK_I: tl.constexpr):
    row = tl.program_id(0)
    # gather index for this row: index[row, :] shape (index_cols,)
    idx = tl.load(index_ptr + row * index_cols + tl.arange(0, BLOCK_I))
    # load x row: x[row, :] shape (input_size,)
    x_row = tl.load(x_ptr + row * input_size + tl.arange(0, BLOCK_X))
    x_row = tl.math.round_rn(x_row)
    # gather: out[row, j] = x_row[index[row, j]]
    gathered = tl.gather(x_row, idx, 0)
    tl.store(out_ptr + row * index_cols + tl.arange(0, BLOCK_I), gathered)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        x = x.contiguous()
        index = index.contiguous()
        batch_size = x.shape[0]
        index_cols = index.shape[1]
        out = torch.empty((batch_size, index_cols), dtype=x.dtype, device=x.device)
        grid = (batch_size,)
        _round_gather_kernel[grid](
            x, index, out,
            self.input_size, index_cols,
            BLOCK_X=self.input_size, BLOCK_I=index_cols,
        )
        return out
