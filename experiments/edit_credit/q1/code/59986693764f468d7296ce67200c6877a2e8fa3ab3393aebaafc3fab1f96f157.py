import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, dim1, dim2,
                                batch, flatten_size,
                                BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    if row < batch:
        base = row * flatten_size
        result_size = dim1
        offs = tl.arange(0, BLOCK_N)
        mask = offs < result_size
        a = tl.load(x_ptr + base + offs, mask=mask, other=0)
        b = tl.load(x_ptr + base + dim1 + offs, mask=mask, other=0)
        # logical_or: nonzero means True
        result = ((a != 0) | (b != 0)).to(tl.int8)
        tl.store(out_ptr + row * result_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.flattened_size = flattened_size

    def forward(self, x):
        batch = x.shape[0]
        dim1 = self.input_dim1
        result_size = dim1
        out = torch.empty((batch, result_size), device=x.device, dtype=torch.bool)
        BLOCK_N = 16
        grid = (batch,)
        _flatten_logical_or_kernel[grid](
            x, out, dim1, self.input_dim2, batch, self.flattened_size,
            BLOCK_N=BLOCK_N,
        )
        return out
