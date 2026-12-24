import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, D, H, W,
    KD, KH, KW,
    OUT_D, OUT_H, OUT_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (OUT_D * OUT_H * OUT_W)
    rem = pid % (OUT_D * OUT_H * OUT_W)
    od = rem // (OUT_H * OUT_W)
    rem2 = rem % (OUT_H * OUT_W)
    oh = rem2 // OUT_W
    ow = rem2 % OUT_W

    # input base for this batch: x[n, :, :, :, :]
    x_base = x_ptr + n * (C * D * H * W)
    # input spatial origin for this output pixel
    x_d0 = od
    x_h0 = oh
    x_w0 = ow

    # input tile: [C, KD, KH, BLOCK_W]
    c_idx = tl.arange(0, C)
    kd_idx = tl.arange(0, KD)
    kh_idx = tl.arange(0, KH)
    bw_idx = tl.arange(0, BLOCK_W)
    in_mask = (bw_idx < OUT_W)
    # x index: c*(D*H*W) + d*(H*W) + h*W + w
    x_off = (c_idx[:, None, None, None] * (D * H * W)
             + (x_d0 + kd_idx[None, :, None, None]) * (H * W)
             + (x_h0 + kh_idx[None, None, :, None]) * W
             + (x_w0 + bw_idx[None, None, None, :]))
    x_tile = tl.load(x_base + x_off, mask=in_mask[None, None, None, :], other=0.0)

    # weight tile: [C, KD, KH, KW]
    kw_idx = tl.arange(0, KW)
    w_off = (c_idx[:, None, None, None] * (KD * KH * KW)
             + kd_idx[None, :, None, None] * (KH * KW)
             + kh_idx[None, None, :, None] * KW
             + kw_idx[None, None, None, :])
    w_tile = tl.load(w_ptr + w_off)

    # conv: sum over C,KD,KH,KW -> [BLOCK_W]
    prod = tl.sum(x_tile * w_tile, axis=(0, 1, 2, 3))
    bias = tl.load(b_ptr)
    val = prod + bias

    # triu: zero where output_w < output_h
    ow_idx = ow + bw_idx
    keep = (ow_idx >= oh) & in_mask
    val = tl.where(keep, val, 0.0)

    # store: out[n, 0, od, oh, ow]
    out_off = n * (OUT_D * OUT_H * OUT_W) + od * (OUT_H * OUT_W) + oh * OUT_W + ow_idx
    tl.store(out_ptr + out_off, val, mask=in_mask)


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
        grid = (N * OUT_D * OUT_H, 1, 1)
        _conv3d_triu_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, out,
            N, C, D, H, W, KD, KH, KW, OUT_D, OUT_H, OUT_W,
            BLOCK_H=1, BLOCK_W=BLOCK_W,
            num_warps=8,
        )
        return out
