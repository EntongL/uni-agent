import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(
    x_ptr, indices_ptr, src_ptr, out_ptr,
    batch_size, input_size, num_classes,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    n_cols = input_size
    # compute softplus for the whole row
    for start in range(0, n_cols, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        sp = tl.log(1.0 + tl.exp(x))
        tl.store(out_ptr + row * n_cols + cols, sp, mask=mask)
    # apply scatter: for each class, out[row, indices[row, c]] = src[row, c]
    for c in range(num_classes):
        idx = tl.load(indices_ptr + row * num_classes + c)
        tl.store(out_ptr + row * n_cols + idx, tl.load(src_ptr + row * num_classes + c))


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        grid = (batch_size,)
        _softplus_scatter_kernel[grid](
            x, indices, src, out,
            batch_size, self.input_size, self.num_classes,
            BLOCK_N=1024,
        )
        return out
