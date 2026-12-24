import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_rot90_kernel(x_ptr, out_ptr, M, N, angle, BLOCK: tl.constexpr):
    # x shape: (1, M, N)
    # y = (x == 0.5)
    # out = rot90(y, angle, dims=(1, 2))
    pid = tl.program_id(0)
    # output shape is (1, N, M) for odd angle, (1, M, N) for even angle
    # rot90 by 1: out[i, j] = y[j, M-1-i]  (dims (1,2), M rows, N cols)
    # rot90 by 2: out[i, j] = y[M-1-i, N-1-j]
    # rot90 by 3: out[i, j] = y[N-1-j, i]
    # We iterate over output elements.
    # For angle 1 or 3, output is (N, M); for angle 0 or 2, output is (M, N).
    if angle == 0:
        out_rows = M
        out_cols = N
    else:
        out_rows = N
        out_cols = M

    total = out_rows * out_cols
    # grid of programs; each handles a block of output elements
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    orow = offs // out_cols
    ocol = offs % out_cols

    if angle == 0:
        yrow = orow
        ycol = ocol
    elif angle == 1:
        # out[i,j] = y[j, M-1-i]
        yrow = ocol
        ycol = M - 1 - orow
    elif angle == 2:
        yrow = M - 1 - orow
        ycol = N - 1 - ocol
    else:
        # angle 3: out[i,j] = y[N-1-j, i]
        yrow = N - 1 - ocol
        ycol = orow

    xv = tl.load(x_ptr + yrow * N + ycol, mask=mask, other=0.0)
    result = (xv == 0.5).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, rotation_angle):
        super().__init__()
        self.input_size = input_size
        self.rotation_angle = rotation_angle % 4

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (1, M, N)
        M = shape[1]
        N = shape[2]
        if self.rotation_angle in (1, 3):
            out_shape = (1, N, M)
        else:
            out_shape = (1, M, N)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out_shape[1] * out_shape[2]
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _eq_rot90_kernel[grid](
            x, out, M, N, self.rotation_angle, BLOCK=BLOCK,
        )
        return out
