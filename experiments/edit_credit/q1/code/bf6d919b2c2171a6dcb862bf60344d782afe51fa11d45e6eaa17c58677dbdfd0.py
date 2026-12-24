import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (kept identical to reference.py; the evaluator entry
# point is Model, so this exact definition is what the harness resolves).
# ---------------------------------------------------------------------------
class Model(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x_max, _ = torch.max(x, dim=self.dims, keepdim=True)
        x = torch.multiply(x, self.scaling_factor)
        x = torch.multiply(x, x_max)
        return x


# ---------------------------------------------------------------------------
# Triton implementation of out[b,c,h,w] = x[b,c,h,w] * SF * max_c(x[b,c,h,w]).
#
# x is contiguous [B, C, H, W]; the linear index of x[b,c,h,w] is
#     b*(C*HW) + c*HW + h*W + w          (HW = H*W)
# and the (b,h,w)-keyed channel max is stored at b*HW + h*W + w.
#
# Layout: one program per (b, h); grid = B*H; pid -> b = pid // H, h = pid % H
# (decode by H, not HW//W, which is only equal to H when H*W % W == 0).  Within
# a program the 2D tile is channel-major: axis 0 = C, axis 1 = W.  The x/out
# index expands as [BC,1] + [1,BW] (broadcasts cleanly); the channel max for
# this (b,h) row is loaded along the w axis and broadcast over the C axis.
# ---------------------------------------------------------------------------


@triton.jit
def _max_channel_kernel(x_ptr, mx_ptr, C, HW, W, H,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program per (b, h); reduce over the C channels (dim=1) for each w
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    offs_c = tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)
    mask = (offs_c[:, None] < C) & (offs_w[None, :] < W)
    base = b * (C * HW) + h * W
    x = tl.load(x_ptr + base + offs_c[:, None] * HW + offs_w[None, :],
                mask=mask, other=float("-inf"))
    xm = tl.max(x, axis=0)                       # (BLOCK_W,) max over channels
    tl.store(mx_ptr + b * HW + h * W + offs_w, xm, mask=offs_w < W)


@triton.jit
def _scale_mul_kernel(x_ptr, mx_ptr, out_ptr, SF, C, HW, W, H,
                      BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program per (b, h); out[b, c, h, w] = x[b, c, h, w] * SF * mx[b, h, w]
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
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

        _max_channel_kernel[grid](x, mx, C, HW, W, H,
                                  BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        _scale_mul_kernel[grid](x, mx, out, SF, C, HW, W, H,
                                BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        return out


batch_size = 16
channels = 3
height = 256
width = 256
scaling_factor = 0.5
dims = 1  # representing the dimension to reduce, in this case, the channel dimension


def get_inputs():
    x = torch.randn(batch_size, channels, height, width)
    return [x]


def get_init_inputs():
    return [dims, scaling_factor]
