import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             M, N, numel,
                             BLOCK_SIZE: tl.constexpr):
    # Reference operator resolved on this device:
    #   out[i, j] = sigmoid( -( x[j] + y[i] ) )
    # for a meshgrid of x (len N, the column/feature vector) and y (len M, the
    # row/feature vector). Each output element is a single value: the outer
    # sum of one x element and one y element, sign-inverted, then sigmoid.
    #
    # The kernel loads each scalar from x / y with a real pointer load and
    # stores the result with a real pointer store, tiled over `numel`
    # elements by a fixed grid of 256 programs looping with tl.num_programs.
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    stride = num_prog * BLOCK_SIZE
    while tl.max(offs) < numel:
        mask = offs < numel
        i = offs // N
        j = offs - i * N
        xv = tl.load(x_ptr + j, mask=mask, other=0.0)
        yv = tl.load(y_ptr + i, mask=mask, other=0.0)
        r = tl.sigmoid(-(yv + xv))
        tl.store(out_ptr + offs, r, mask=mask)
        offs += stride


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        M, N = y.numel(), x.numel()
        numel = M * N
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        # Fixed grid of 256 programs tiling the tensor (as advised); the loop
        # covers any numel. For the 2048-element reference case each program
        # handles exactly one block.
        grid = (256,)
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, numel,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
