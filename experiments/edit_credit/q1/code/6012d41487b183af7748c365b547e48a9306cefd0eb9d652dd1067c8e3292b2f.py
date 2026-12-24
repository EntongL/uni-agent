import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, dim0, dim2, dim3, TILE: tl.constexpr):
    # Each program handles one (dim0, dim2) slice, reduces over dim1=128
    pid0 = tl.program_id(0)
    pid2 = tl.program_id(1)
    # dim1 size is 128
    dim1 = 128
    offs = tl.arange(0, TILE)
    mask = offs < dim1
    vals = tl.load(x_ptr + (pid0 * dim2 + pid2) * dim1 + offs, mask=mask, other=-float('inf'))
    m = tl.max(vals)
    result = tl.sigmoid(m)
    # output shape: (dim0, 1, dim2)
    tl.store(out_ptr + pid0 * dim2 + pid2, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        dim0, dim1, dim2, dim3 = x.shape
        out = torch.empty((dim0, 1, dim2), device=x.device, dtype=x.dtype)
        TILE = 128
        grid = (dim0, dim2)
        _max_sigmoid_kernel[grid](x, out, dim0, dim2, dim3, TILE=TILE)
        return out
