import torch
import torch.nn as nn
import triton
import triton.language as tl

MAX_NDIM = 8


@triton.jit
def _repeat_interleave_tan_kernel(X, Y, R, dim, ndim,
                                  OS, SH, IST, OSH, total,
                                  BLOCK_SIZE: tl.constexpr,
                                  MAX_NDIM: tl.constexpr):
    # OS[i]   : out-stride of axis i (row-major over out_shape)
    # SH[i]   : out_shape[i]
    # IST[i]  : in-stride of axis i (row-major over shape)
    # OSH[i]  : shape[i]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decompose output flat index offs into out multi-index, map dim axis,
    # recompute input flat index.  Statically unrolled over MAX_NDIM axes.
    o = offs
    s = tl.zeros((BLOCK_SIZE,), dtype=offs.dtype)
    for i in tl.static_range(MAX_NDIM):
        active = i < ndim
        m_i = tl.where(active, (o // OS[i]) % SH[i], 0)
        inp_i = tl.where(i == dim, m_i // R, m_i)
        s += tl.where(active, inp_i * IST[i], 0)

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

        OS = [1] * ndim
        IST = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            OS[i] = OS[i + 1] * out_shape[i + 1]
            IST[i] = IST[i + 1] * shape[i + 1]

        total = 1
        for d in out_shape:
            total *= d

        y = torch.empty(tuple(out_shape), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)

        OS_pad = [OS[i] if i < ndim else 1 for i in range(MAX_NDIM)]
        SH_pad = [out_shape[i] if i < ndim else 1 for i in range(MAX_NDIM)]
        IST_pad = [IST[i] if i < ndim else 1 for i in range(MAX_NDIM)]
        OSH_pad = [shape[i] if i < ndim else 1 for i in range(MAX_NDIM)]

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](
            x_flat, y_flat, R, dim, ndim,
            OS_pad, SH_pad, IST_pad, OSH_pad, total,
            BLOCK_SIZE=BLOCK_SIZE, MAX_NDIM=MAX_NDIM)
        return y
