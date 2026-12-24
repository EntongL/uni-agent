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
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid = tl.program_id(0)

    i0 = pid // (WOUT // BLOCK_J)
    j0 = (pid % (WOUT // BLOCK_J)) * BLOCK_J

    b = i0 // HOUT
    i = i0 % HOUT

    ii = tl.arange(0, BLOCK_I)
    jj = tl.arange(0, BLOCK_J)
    mask2 = (i + ii[:, None] < HOUT) & (j0 + jj[None, :] < WOUT)

    # x[b][j][i] : x_ptr = X + b*sb + (j0+jj)*sh + (i+ii)*sw
    xp = X + b * stride_xb + (i + ii[:, None]) * stride_xw + (j0 + jj[None, :]) * stride_xh
    x = tl.load(xp, mask=mask2)

    # m[b][i][j] : m_ptr = M + b*sb + (i+ii)*sh + (j0+jj)*sw
    mp = M + b * stride_mb + (i + ii[:, None]) * stride_mh + (j0 + jj[None, :]) * stride_mw
    m = tl.load(mp, mask=mask2)

    o = x * m

    op = Out + b * stride_ob + (i + ii[:, None]) * stride_oh + (j0 + jj[None, :]) * stride_ow
    tl.store(op, o, mask=mask2)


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

        # Choose block sizes so total grid <= 65535
        # grid = B * HOUT * (WOUT // BLOCK_J)
        # Try BLOCK_I=1, BLOCK_J=WOUT first -> grid = B*HOUT = 4096 (fine)
        # But we need to cover all j in WOUT. Use BLOCK_J=WOUT, BLOCK_I=1.
        BLOCK_I = 1
        BLOCK_J = triton.next_power_of_2(WOUT)

        grid = (B * HOUT,)
        _transpose_multiply_kernel[grid](
            x, m, out,
            B, H, W,
            HOUT, WOUT,
            x.stride(0), x.stride(1), x.stride(2),
            m.stride(0), m.stride(1), m.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_I=BLOCK_I,
            BLOCK_J=BLOCK_J,
        )
        return out
