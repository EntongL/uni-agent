import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(
    X, M, Out,
    B, H, W,
    HOUT, WOUT,
    stride_xb, stride_xh, stride_xw,
    stride_mb, stride_mh, stride_mw,
    stride_ob, stride_oh, stride_ow,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < WOUT

    # x[b][j][i]  (transpose of dim0=1,dim1=2)
    xp = X + b * stride_xb + j * stride_xh + (i + offs) * stride_xw
    x = tl.load(xp, mask=mask)

    # m[b][i][j]
    mp = M + b * stride_mb + i * stride_mh + (j + offs) * stride_mw
    m = tl.load(mp, mask=mask)

    o = x * m

    op = Out + b * stride_ob + i * stride_oh + (j + offs) * stride_ow
    tl.store(op, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        m = self.multiply_tensor
        HOUT = m.shape[1]
        WOUT = m.shape[2]

        x = x.contiguous()
        m = m.contiguous()

        out = torch.empty((B, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(WOUT)
        grid = (B, HOUT, WOUT)
        _transpose_multiply_kernel[grid](
            x, m, out,
            B, H, W,
            HOUT, WOUT,
            x.stride(0), x.stride(1), x.stride(2),
            m.stride(0), m.stride(1), m.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
