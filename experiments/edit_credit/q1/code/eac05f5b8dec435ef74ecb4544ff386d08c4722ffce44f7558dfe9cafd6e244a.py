import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(
    x_ptr, m_ptr, out_ptr,
    B, H, W,
    xsb, xsh, xsw,
    msb, msh, msw,
    osb, osh, osw,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # x has shape (B, H, W); m and out have shape (B, W, H).
    # out[b, j, k] = x[b, k, j] * m[b, j, k]
    b = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    h = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pw * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < W) & (w[None, :] < H)

    x_off = b * xsb + w[None, :] * xsh + h[:, None] * xsw
    m_off = b * msb + h[:, None] * msh + w[None, :] * msw
    o_off = b * osb + h[:, None] * osh + w[None, :] * osw

    xv = tl.load(x_ptr + x_off, mask=mask)
    mv = tl.load(m_ptr + m_off, mask=mask)
    tl.store(out_ptr + o_off, xv * mv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        # transposed result has shape (B, W, H); multiply tensor is (B, W, H)
        out = torch.empty((B, W, H), device=x.device, dtype=x.dtype)

        xsb, xsh, xsw = x.stride()
        m = self.multiply_tensor
        msb, msh, msw = m.stride()
        osb, osh, osw = out.stride()

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, triton.cdiv(W, BLOCK_H), triton.cdiv(H, BLOCK_W))
        _transpose_mul_kernel[grid](
            x, m, out,
            B, H, W,
            xsb, xsh, xsw,
            msb, msh, msw,
            osb, osh, osw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
