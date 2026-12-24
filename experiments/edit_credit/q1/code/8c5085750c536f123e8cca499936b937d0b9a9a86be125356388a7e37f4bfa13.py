import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                          input_size: tl.constexpr, index_cols: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, index_cols)
    idx = tl.load(index_ptr + row * index_cols + cols)
    vals = tl.load(x_ptr + row * input_size + idx)
    rounded = tl.where(vals >= 0,
                       tl.floor(vals + 0.5),
                       tl.ceil(vals - 0.5))
    tl.store(out_ptr + row * index_cols + cols, rounded)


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
        out = torch.empty(index.shape, dtype=x.dtype, device=x.device)
        grid = (index.shape[0],)
        _round_gather_kernel[grid](
            x, index, out,
            input_size=self.input_size,
            index_cols=index.shape[1],
        )
        return out
