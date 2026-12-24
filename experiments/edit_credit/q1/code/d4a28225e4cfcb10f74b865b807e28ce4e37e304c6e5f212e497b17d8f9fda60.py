import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_interleave_kernel(
    x_ptr, out_ptr,
    M, N,
    xs0, xs1,          # input strides (elements) for (row, col)
    BLOCK: tl.constexpr,
):
    # 1D program over output columns-blocks x row handled by 2D grid
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)

    offs_c = pid_c * BLOCK + tl.arange(0, BLOCK)
    c_mask = offs_c < N

    # output rows for this program: a contiguous pair of source rows expands to
    # two output rows. We handle one source row per program to keep mapping exact.
    src_row = pid_r
    # output rows produced by this source row are 2*src_row and 2*src_row+1
    base_in = src_row * xs0 + offs_c * xs1
    in_mask = c_mask

    val = tl.load(x_ptr + base_in, mask=in_mask, other=0.0)
    val = tl.maximum(val, 0.0)

    out_base = offs_c
    tl.store(out_ptr + (2 * src_row) * N + out_base, val, mask=in_mask)
    tl.store(out_ptr + (2 * src_row + 1) * N + out_base, val, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, N = x.shape
        xs0 = x.stride(0)
        xs1 = x.stride(1)
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (triton.cdiv(N, BLOCK), M)
        _relu_interleave_kernel[grid](x, out, M, N, xs0, xs1, BLOCK=BLOCK)
        return out
