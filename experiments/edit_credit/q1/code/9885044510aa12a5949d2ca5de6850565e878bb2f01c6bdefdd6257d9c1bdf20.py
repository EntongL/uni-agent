import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_add_bias_kernel(
    x_ptr,          # *f32 [B, H, W]
    bias_ptr,       # *f32 [H, W]
    out_ptr,        # *f32 [B, H, W]
    B, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    hi = tl.program_id(1)
    wi = tl.program_id(2)

    h_off = hi * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = wi * BLOCK_W + tl.arange(0, BLOCK_W)

    h_mask = h_off < H
    w_mask = w_off < W
    in_bounds = h_mask[:, None] & w_mask[None, :]

    # element positions in the [H, W] matrix
    # triu keeps j >= i  (column index >= row index)
    triu = (w_off[None, :] >= h_off[:, None])

    # base row pointer for this batch
    x_row = x_ptr + b * H * W
    elem_off = h_off[:, None] * W + w_off[None, :]

    xv = tl.load(x_row + elem_off, mask=in_bounds, other=0.0)
    xv = tl.minimum(tl.maximum(xv, 0.0), 1.0)
    xv = tl.where(triu & in_bounds, xv, 0.0)

    bv = tl.load(bias_ptr + elem_off, mask=in_bounds, other=0.0)

    out = xv + bv
    tl.store(out_ptr + b * H * W + elem_off, out, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        self.bias = self.bias.contiguous()
        x_c = x.contiguous()

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        # grid over batch, then tile the [H, W] plane
        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _clamp_triu_add_bias_kernel[grid](
            x_c, self.bias, out,
            B, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
