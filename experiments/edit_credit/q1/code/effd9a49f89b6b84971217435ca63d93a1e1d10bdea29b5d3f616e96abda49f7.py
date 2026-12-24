import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(XT, MUL, OUT,
                          B, W, H,
                          BLOCK_SIZE: tl.constexpr):
    # XT is the contiguous (B, W, H) tensor produced by
    # torch.transpose(x, dim0, dim1).contiguous(), so XT[b, w, h]
    # == x[b, h, w].  MUL has shape (B, W, H).
    # out[b, w, h] = XT[b, w, h] * MUL[b, w, h]
    b = tl.program_id(0)
    wi = tl.program_id(1)
    hi = tl.program_id(2)

    offs_w = wi * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_h = hi * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_w[:, None] < W) & (offs_h[None, :] < H)

    base = b * (W * H)
    w_off = offs_w[:, None] * H + offs_h[None, :]

    xt = tl.load(XT + base + w_off, mask=mask, other=0.0)
    m = tl.load(MUL + base + w_off, mask=mask, other=0.0)

    tl.store(OUT + base + w_off, xt * m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        xt = torch.transpose(x, self.dim0, self.dim1).contiguous()
        B, W, H = xt.shape
        out = torch.empty_like(xt)
        BLOCK_SIZE = 16
        grid = (B, triton.cdiv(W, BLOCK_SIZE), triton.cdiv(H, BLOCK_SIZE))
        _transpose_mul_kernel[grid](xt, self.multiply_tensor, out, B, W, H,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
