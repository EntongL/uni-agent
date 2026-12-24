import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_bias_kernel(
    X, BIAS, OUT,
    B, H, W,
    sXb, sXh, sXw,
    sBh, sBw,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    mask_hw = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    x_ptrs = X + pid_b * sXb + offs_h[:, None] * sXh + offs_w[None, :] * sXw
    xv = tl.load(x_ptrs, mask=mask_hw, other=0.0)
    # clamp to [0, 1]
    xv = tl.maximum(tl.minimum(xv, 1.0), 0.0)

    # triu: keep element where row h <= col w, else 0
    triu_mask = (offs_h[:, None] <= offs_w[None, :]) & mask_hw
    xv = tl.where(triu_mask, xv, 0.0)

    b_ptrs = BIAS + offs_h[:, None] * sBh + offs_w[None, :] * sBw
    bv = tl.load(b_ptrs, mask=mask_hw, other=0.0)

    out = xv + bv

    out_ptrs = OUT + pid_b * sXb + offs_h[:, None] * sXh + offs_w[None, :] * sXw
    tl.store(out_ptrs, out, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = 32
        BLOCK_W = 32
        # pad block dims up to next pow2 >= H,W
        BLOCK_H = triton.next_power_of_2(max(1, H))
        BLOCK_W = triton.next_power_of_2(max(1, W))

        sXb, sXh, sXw = x.stride()
        sBh, sBw = self.bias.stride()

        grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _clamp_triu_bias_kernel[grid](
            x, self.bias, out,
            B, H, W,
            sXb, sXh, sXw,
            sBh, sBw,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
