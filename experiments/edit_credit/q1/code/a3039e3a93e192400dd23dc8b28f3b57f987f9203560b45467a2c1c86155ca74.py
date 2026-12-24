import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or(x_ptr, out_ptr, dim1, channels, height, width):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < dim1
    # x is [batch, channels, height, width]
    # flattened index i maps to x[batch, i // (height*width), (i % (height*width)) // width, i % width]
    # but since we only need the first dim1 elements (dim1 <= channels*height*width),
    # and the tensor is contiguous, we can just use linear indexing
    base = pid * channels * height * width
    a = tl.load(x_ptr + base + offs, mask=mask, other=0)
    b = tl.load(x_ptr + base + dim1 + offs, mask=mask, other=0)
    result = ((a != 0) | (b != 0)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + pid * dim1 + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.flattened_size = flattened_size

    def forward(self, x):
        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty(batch, self.input_dim1, dtype=torch.bool, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(self.input_dim1))
        grid = (batch,)
        _flatten_logical_or[grid](x, out, self.input_dim1, channels, height, width, BLOCK=BLOCK)
        return out
