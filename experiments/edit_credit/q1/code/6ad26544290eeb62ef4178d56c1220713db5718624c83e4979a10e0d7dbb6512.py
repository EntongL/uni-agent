import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(X, M, OUT,
                               B, H, W,
                               BLOCK_B: tl.constexpr,
                               BLOCK_M: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)

    b_off = b * BLOCK_B
    m_off = m * BLOCK_M

    b_mask = b_off < B
    m_mask = m_off < W

    # output[b, j, i] = x[b, i, j] * M[b, j, i]
    # X layout (B, H, W): X[b, i, j] at (b*H + i)*W + j
    b_idx = b_off[:, None]
    i_idx = m_off[None, :]
    j_idx = m_off[None, :]

    x_off = (b_idx * H + i_idx) * W + j_idx
    x_mask = (b_mask[:, None] & m_mask[None, :]) & (j_idx < W)
    xv = tl.load(X + x_off, mask=x_mask, other=0.0)

    m_off2 = (b_idx * W + j_idx) * H + i_idx
    mv = tl.load(M + m_off2, mask=x_mask, other=0.0)

    res = xv * mv

    out_off = (b_idx * W + j_idx) * H + i_idx
    tl.store(OUT + out_off, res, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        x = torch.transpose(x, self.dim0, self.dim1)
        B, W, H = x.shape
        out = torch.empty_like(x)
        BLOCK_B = 1
        BLOCK_M = 32
        grid = (B, triton.cdiv(W, BLOCK_M))
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            B, H, W,
            BLOCK_B=BLOCK_B, BLOCK_M=BLOCK_M,
        )
        return out
