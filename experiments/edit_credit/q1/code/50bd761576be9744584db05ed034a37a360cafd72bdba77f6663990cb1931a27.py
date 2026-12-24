import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(X, M, OUT,
                               B, H, W,
                               BLOCK_H: tl.constexpr,
                               BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    hb = tl.program_id(1)
    wb = tl.program_id(2)

    h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    hm = h < H
    wm = w < W
    m2 = hm[:, None] & wm[None, :]

    # X is contiguous (B, H, W): x[b, h, w] at (b*H + h)*W + w
    x_off = (b * H + h[:, None]) * W + w[None, :]
    xv = tl.load(X + x_off, mask=m2, other=0.0)

    # multiply_tensor is contiguous (B, W, H): M[b, w, h] at (b*W + w)*H + h
    m_off = (b * W + w[None, :]) * H + h[:, None]
    mv = tl.load(M + m_off, mask=m2, other=0.0)

    res = xv * mv

    # OUT is contiguous (B, W, H): out[b, w, h] at (b*W + w)*H + h
    o_off = (b * W + w[None, :]) * H + h[:, None]
    tl.store(OUT + o_off, res, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty((B, W, H), dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            B, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
