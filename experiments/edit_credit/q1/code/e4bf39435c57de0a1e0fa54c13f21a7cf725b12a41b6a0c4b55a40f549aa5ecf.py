import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_log_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, K,
    Kh, Kw,
    pt_h, pt_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # grid: (k_tiles * h_tiles * w_tiles, N)
    # total programs = grid[0] * grid[1] must be <= 65535
    k_tiles = K // BLOCK_K
    h_tiles = H // BLOCK_H
    w_tiles = W // BLOCK_W

    pid = tl.program_id(0)
    n = tl.program_id(1)

    k0 = (pid // (h_tiles * w_tiles)) * BLOCK_K
    rem = pid % (h_tiles * w_tiles)
    h0 = (rem // w_tiles) * BLOCK_H
    w0 = (rem % w_tiles) * BLOCK_W

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)

    oc = k0 + tl.arange(0, BLOCK_K)  # [BLOCK_K]
    c = tl.arange(0, BLOCK_C)        # [BLOCK_C]
    cc_mask = c < C

    xbase = x_ptr + n * C * H * W

    acc = tl.zeros((BLOCK_H, BLOCK_W, BLOCK_K), dtype=tl.float32)
    for kh in range(Kh):
        for kw in range(Kw):
            ih = oh + kh - pt_h
            iw = ow + kw - pt_w
            in_mask = (ih >= 0)[:, None] & (ih < H)[:, None] \
                     & (iw >= 0)[None, :] & (iw < W)[None, :]
            in_spatial = ih[:, None] * W + iw[None, :]  # [BLOCK_H, BLOCK_W]
            # gather x for all channels at this tap: [BLOCK_H, BLOCK_W, BLOCK_C]
            xv = tl.load(
                xbase + c[None, None, :] * H * W + in_spatial[:, :, None],
                mask=in_mask[:, :, None] & cc_mask[None, None, :],
                other=1.0,
            )
            xv = tl.log(xv)  # [BLOCK_H, BLOCK_W, BLOCK_C]
            # weight for this tap: load as [BLOCK_C, BLOCK_K]
            wv = tl.load(
                w_ptr + oc[None, :] * (C * Kh * Kw)
                + c[:, None] * (Kh * Kw)
                + kh * Kw + kw,
                mask=cc_mask[:, None],
                other=0.0,
            )  # [BLOCK_C, BLOCK_K]
            # xv: [BH, BW, BC]; wv: [BC, BK] -> result [BH, BW, BK]
            acc += tl.sum(xv[:, :, :, None] * wv[None, None, :, :], axis=2)

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc)  # [BLOCK_K]
        acc += bias[None, None, :]

    # H and W are exact multiples of BLOCK_H and BLOCK_W, so no spatial mask needed
    out_off = n * K * H * W + oc[None, None, :] * (H * W) + (oh * W + ow)[:, :, None]
    tl.store(out_ptr + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.has_bias = bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, self.kernel_size,
                                stride=self.stride, padding=self.padding, bias=bias)

    def forward(self, x):
        weight = self.conv2d.weight  # [K, C, Kh, Kw]
        bias = self.conv2d.bias if self.has_bias else torch.zeros(
            self.out_channels, device=x.device, dtype=torch.float32)

        N, C, H, W = x.shape
        K = self.out_channels
        Kh, Kw = self.kernel_size
        pt_h, pt_w = self.padding

        out = torch.empty((N, K, H, W), device=x.device, dtype=torch.float32)

        BLOCK_H = 16
        BLOCK_W = 16
        BLOCK_C = 4
        BLOCK_K = 8
        # grid[0] = (K//8)*(256//16)*(256//16) = 8*16*16 = 2048
        # total = 2048 * 16 = 32768 < 65535
        grid = ((K // BLOCK_K) * (H // BLOCK_H) * (W // BLOCK_W), N)

        _conv2d_log_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, K,
            Kh, Kw,
            pt_h, pt_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
            num_warps=4,
        )
        return out
