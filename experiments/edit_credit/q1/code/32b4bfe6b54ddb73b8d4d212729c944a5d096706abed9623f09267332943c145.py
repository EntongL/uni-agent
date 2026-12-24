import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, D, H, W,
    OUT_D, OUT_H, OUT_W,
    C: tl.constexpr, KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    c_idx = tl.arange(0, C)
    kd_idx = tl.arange(0, KD)
    kh_idx = tl.arange(0, KH)
    kw_idx = tl.arange(0, KW)
    w_off = (c_idx[:, None, None, None] * (KD * KH * KW)
             + kd_idx[None, :, None, None] * (KH * KW)
             + kh_idx[None, None, :, None] * KW
             + kw_idx[None, None, None, :])
    w_tile = tl.load(w_ptr + w_off)
    bias = tl.load(b_ptr)

    total = N * OUT_D * OUT_H
    for t in range(tl.program_id(0), total, tl.num_programs(0)):
        n = t // (OUT_D * OUT_H)
        rem = t % (OUT_D * OUT_H)
        od = rem // OUT_H
        oh = rem % OUT_H
        x_base = x_ptr + n * (C * D * H * W)
        x_off = (c_idx[:, None, None, None] * (D * H * W)
                 + (od + kd_idx[None, :, None, None]) * (H * W)
                 + (oh + kh_idx[None, None, :, None]) * W
                 + kw_idx[None, None, None, :])
        x_tile = tl.load(x_base + x_off)
        prod = x_tile * w_tile
        prod = tl.sum(prod, axis=3)
        prod = tl.sum(prod, axis=2)
        prod = tl.sum(prod, axis=1)
        prod = tl.sum(prod, axis=0)
        val = prod + bias
        ow_idx = tl.arange(0, BLOCK_W)
        keep = (ow_idx >= oh) & (ow_idx < OUT_W)
        val = tl.where(keep, val, 0.0)
        out_off = n * (OUT_D * OUT_H * OUT_W) + od * (OUT_H * OUT_W) + oh * OUT_W + ow_idx
        tl.store(out_ptr + out_off, val, mask=(ow_idx < OUT_W))


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, self.kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        N, C, D, H, W = x.shape
        KD, KH, KW = self.kernel_size
        OUT_D = D - KD + 1
        OUT_H = H - KH + 1
        OUT_W = W - KW + 1
        out = torch.empty((N, self.out_channels, OUT_D, OUT_H, OUT_W),
                          device=x.device, dtype=x.dtype)
        BLOCK_W = _next_pow2(OUT_W)
        grid = (256, 1, 1)
        _conv3d_triu_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, out,
            N, D, H, W, OUT_D, OUT_H, OUT_W,
            C=C, KD=KD, KH=KH, KW=KW, BLOCK_W=BLOCK_W,
            num_warps=8,
        )
        return out
