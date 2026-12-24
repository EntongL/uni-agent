import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    B, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)

    # 2D tile indices over (H, W) for this batch element
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    # x layout: (B, H, W) contiguous -> x[b, h, w] at b*H*W + h*W + w
    base = b * H * W
    ptrs = x_ptr + base + offs_h[:, None] * W + offs_w[None, :]

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # clamp to [0, 1]
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    # triu on the (H, W) matrix: keep where col >= row (w >= h)
    triu_mask = (offs_w[None, :] >= offs_h[:, None])
    x = tl.where(triu_mask & mask2d, x, 0.0)

    # bias layout: (H, W) contiguous -> bias[h, w] at h*W + w
    bptrs = bias_ptr + offs_h[:, None] * W + offs_w[None, :]
    bias = tl.load(bptrs, mask=mask2d, other=0.0)

    res = x + bias

    optrs = out_ptr + base + offs_h[:, None] * W + offs_w[None, :]
    tl.store(optrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        # one program per batch element; tile covers full (H, W) matrix
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B,)
        _clamp_triu_bias_kernel[grid](
            x, self.bias, out,
            B, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
