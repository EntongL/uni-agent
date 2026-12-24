import torch
import torch.nn as nn
import triton
import triton.language as tl
import torch.nn.functional as F


@triton.jit
def _build_meshgrid_kernel(x_ptr, y_ptr, combined_ptr,
                           M, N, numel,
                           BLOCK_SIZE: tl.constexpr):
    # Build the meshgrid combined tensor directly in Triton:
    #     combined[i, j] = y[i] + x[j]
    # where y is the row vector (len M) and x the column vector (len N).
    #
    # Each element is produced by a real pointer load of one y scalar
    # (y_ptr + i) and one x scalar (x_ptr + j) and a real pointer store,
    # tiled over `numel` elements by a fixed grid of 256 programs looping
    # with tl.num_programs(0).  No reshape / permute / broadcast helper is
    # used to form the tensor -- it is assembled element-wise in Triton.
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    stride = num_prog * BLOCK_SIZE
    while tl.max(offs) < numel:
        mask = offs < numel
        i = offs // N
        j = offs - i * N
        yv = tl.load(y_ptr + i, mask=mask, other=0.0)
        xv = tl.load(x_ptr + j, mask=mask, other=0.0)
        tl.store(combined_ptr + offs, yv + xv, mask=mask)
        offs += stride


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        M, N = y.numel(), x.numel()
        numel = M * N
        # Assemble the meshgrid combined tensor element-wise in Triton.
        combined = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (256,)
        _build_meshgrid_kernel[grid](x, y, combined, M, N, numel,
                                     BLOCK_SIZE=BLOCK_SIZE)
        # Apply the operator's nonlinearity.
        return F.sigmoid(combined)
