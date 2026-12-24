import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, dim1, dim2,
                                batch, flatten_size,
                                BLOCK_B: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one batch row
    row = pid
    if row < batch:
        base = row * flatten_size
        # load the two slices and compute logical_or
        # slice1: [0, dim1), slice2: [dim1, dim2)
        # result size = dim2 - dim1? No: logical_or of x[:, :dim1] and x[:, dim1:dim2]
        # x[:, :dim1] has size dim1, x[:, dim1:dim2] has size dim2 - dim1
        # For logical_or to work, they must have same shape or be broadcastable
        # dim1=4, dim2=8, so slice1 size=4, slice2 size=4. Result size=4.
        # Actually torch.logical_or requires same shape. dim1=4, dim2-dim1=4. OK.
        result_size = dim1  # both slices have size dim1
        offs = tl.arange(0, BLOCK_N)
        mask = offs < result_size
        a = tl.load(x_ptr + base + offs, mask=mask, other=0)
        b = tl.load(x_ptr + base + dim1 + offs, mask=mask, other=0)
        result = tl.logical_or(a != 0, b != 0)
        tl.store(out_ptr + row * result_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.flattened_size = flattened_size

    def forward(self, x):
        batch = x.shape[0]
        flatten_size = self.flattened_size
        dim1 = self.input_dim1
        dim2 = self.input_dim2
        result_size = dim1  # min(dim1, dim2 - dim1) for broadcastable logical_or
        # Actually result_size should be the size of the broadcast result
        # x[:, :dim1] has size dim1, x[:, dim1:dim2] has size dim2-dim1
        # They must be same size for element-wise op
        result_size = dim1
        out = torch.empty((batch, result_size), device=x.device, dtype=torch.bool)
        BLOCK_N = 16
        grid = (batch,)
        _flatten_logical_or_kernel[grid](
            x, out, dim1, dim2, batch, flatten_size,
            BLOCK_B=1, BLOCK_N=BLOCK_N,
        )
        return out
