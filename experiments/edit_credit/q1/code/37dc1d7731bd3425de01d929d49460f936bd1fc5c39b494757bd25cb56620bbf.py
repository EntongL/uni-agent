import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_channel_kernel(x_ptr, mx_ptr, C, HW, W,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program per (b, h); reduce over the C channels (dim=1) for each w
    pid = tl.program_id(0)
    b = pid // (HW // W)
    h = pid % (HW // W)
    offs_c = tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_c[:, None] < C) & (offs_w[None, :] < W)
    # x[b, c, h, w] -> b*(C*HW) + c*HW + h*W + w ; 2D tile (c, w)
    base = b * (C * HW) + h * W
    x = tl.load(x_ptr + base + offs_c[:, None] * HW + offs_w[None, :],
                mask=mask, other=float("-inf"))
    xm = tl.max(x, axis=0)                       # (BLOCK_W,) max over channels
    tl.store(mx_ptr + b * HW + h * W + offs_w, xm, mask=offs_w < W)


@triton.jit
def _scale_mul_kernel(x_ptr, mx_ptr, out_ptr, SF, C, HW, W,
                      BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program per (b, h); out[b, c, h, w] = x[b, c, h, w] * SF * mx[b, h, w]
    pid = tl.program_id(0)
    b = pid // (HW // W)
    h = pid % (HW // W)
    offs_c = tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_c[:, None] < C) & (offs_w[None, :] < W)
    base = b * (C * HW) + h * W
    x = tl.load(x_ptr + base + offs_c[:, None] * HW + offs_w[None, :],
                mask=mask, other=0.0)
    xm = tl.load(mx_ptr + b * HW + h * W + offs_w, mask=offs_w < W, other=0.0)
    r = x * SF * xm[None, :]
    tl.store(out_ptr + base + offs_c[:, None] * HW + offs_w[None, :], r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.dims = int(dims)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        mx = torch.empty((B, HW), device=x.device, dtype=x.dtype)
        SF = self.scaling_factor

        BLOCK_C = max(triton.next_power_of_2(C), 1)
        BLOCK_W = min(128, triton.next_power_of_2(W))
        grid = (B * H,)

        _max_channel_kernel[grid](x, mx, C, HW, W,
                                  BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        _scale_mul_kernel[grid](x, mx, out, SF, C, HW, W,
                                BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        return out
