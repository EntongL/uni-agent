import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(x_ptr, index_ptr, out_ptr,
                          input_size: tl.constexpr,
                          num_cols: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, num_cols)
    idx = tl.load(index_ptr + row * num_cols + cols)
    vals = tl.load(x_ptr + row * input_size + idx)
    vals = tl.math.round(vals)
    tl.store(out_ptr + row * num_cols + cols, vals)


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
        num_cols = index.shape[1]
        out = torch.empty((batch_size, num_cols),
                          dtype=x.dtype, device=x.device)
        grid = (batch_size,)
        _round_gather_kernel[grid](
            x, index, out,
            input_size=self.input_size,
            num_cols=num_cols,
        )
        return out
