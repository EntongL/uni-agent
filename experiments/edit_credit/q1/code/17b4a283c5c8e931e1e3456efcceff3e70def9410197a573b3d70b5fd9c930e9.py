import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(x_ptr, indices_ptr, src_ptr, out_ptr,
                              input_size, num_classes,
                              BLOCK_X: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    # load x row and apply softplus
    cols = tl.arange(0, BLOCK_X)
    x_mask = cols < input_size
    x = tl.load(x_ptr + row * input_size + cols, mask=x_mask, other=0.0)
    result = tl.log(1.0 + tl.exp(x))
    # apply scatter: for each class c, out[row, indices[row,c]] = src[row,c]
    c_cols = tl.arange(0, BLOCK_C)
    c_mask = c_cols < num_classes
    idx = tl.load(indices_ptr + row * num_classes + c_cols, mask=c_mask, other=0)
    src_val = tl.load(src_ptr + row * num_classes + c_cols, mask=c_mask, other=0.0)
    # for each column, check if any class scatters to it
    # build a mask of which columns are targeted
    for c in tl.range(0, num_classes):
        idx_c = tl.load(indices_ptr + row * num_classes + c)
        src_c = tl.load(src_ptr + row * num_classes + c)
        result = tl.where(cols == idx_c, src_c, result)
    tl.store(out_ptr + row * input_size + cols, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        out = torch.empty_like(x)
        BLOCK_X = 1024
        BLOCK_C = 8
        grid = (x.shape[0],)
        _softplus_scatter_kernel[grid](
            x, indices, src, out,
            self.input_size, self.num_classes,
            BLOCK_X=BLOCK_X, BLOCK_C=BLOCK_C,
        )
        return out
