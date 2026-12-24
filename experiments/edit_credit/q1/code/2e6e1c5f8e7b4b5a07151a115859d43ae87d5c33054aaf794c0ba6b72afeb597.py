import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(X, Y, R, out_shape_dim, OS_dim, IST_dim, total,
                                  BLOCK_SIZE: tl.constexpr):
    # X, Y are contiguous 1-D views.  Output flat index o decomposes along the
    # repeated axis as: m_dim = (o // OS_dim) % out_shape_dim, where OS_dim is
    # the row-major stride of that axis in the output.  The input flat index is
    # obtained by replacing the axis-dim contribution m_dim*OS_dim with
    # (m_dim // R) * IST_dim.  All other axes are unchanged, so this exact
    # rewrite holds (in particular for 1-D tensors and for a trailing dim).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    m_dim = (offs // OS_dim) % out_shape_dim
    s = offs - m_dim * OS_dim + (m_dim // R) * IST_dim
    x = tl.load(X + s, mask=mask)
    y = tl.tan(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        dim = self.repeat_interleave_dim

        shape = list(x.shape)
        ndim = len(shape)
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * R

        # row-major strides of the repeated axis in output and input
        OS_dim = 1
        IST_dim = 1
        for i in range(dim + 1, ndim):
            OS_dim *= out_shape[i]
            IST_dim *= shape[i]

        total = 1
        for d in out_shape:
            total *= d

        y = torch.empty(tuple(out_shape), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](
            x_flat, y_flat, R, out_shape[dim], OS_dim, IST_dim, total,
            BLOCK_SIZE=BLOCK_SIZE)
        return y
