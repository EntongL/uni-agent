import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_log_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    H, W, N, C, K,
    Kh, Kw,
    pt_h, pt_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT_C: tl.constexpr,
):
    pid = tl.program_id(0)
    h_tiles = H // BLOCK_H
    w_tiles = W // BLOCK_W
    k_tiles = OUT_C // BLOCK_K

    k0 = (pid // (h_tiles * w_tiles)) * BLOCK_K
    rem = pid % (h_tiles * w_tiles)
    h0 = (rem % h_tiles) * BLOCK_H
    w0 = (rem // h_tiles) * BLOCK_W

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    out_mask = (oh < H)[:, None] & (ow < W)[None, :]

    spatial_off = oh[:, None] * W + ow[None, :]  # [BLOCK_H, BLOCK_W]
    oc = k0 + tl.arange(0, BLOCK_K)  # [BLOCK_K]

    acc = tl.zeros((BLOCK_H, BLOCK_W, BLOCK_K), dtype=tl.float32)
    for kh in range(Kh):
        for kw in range(Kw):
            ih = oh + kh - pt_h
            iw = ow + kw - pt_w
            in_mask = (ih >= 0)[:, None] & (ih < H)[:, None] \
                     & (iw >= 0)[None, :] & (iw < W)[None, :]
            in_spatial = ih[:, None] * W + iw[None, :]  # [BLOCK_H, BLOCK_W]
            for c in range(C):
                for n in range(N):
                    x_val = tl.load(
                        x_ptr + n * C * H * W + c * H * W + in_spatial,
                        mask=in_mask,
                        other=1.0,
                    )
                    x_log = tl.log(x_val)  # [BLOCK_H, BLOCK_W]
                    # weight [K, C, Kh, Kw]: weight[k, c, kh, kw]
                    w_val = tl.load(
                        w_ptr + oc[:, None] * (C * Kh * Kw)
                        + c * (Kh * Kw) + kh * Kw + kw,
                    )  # [BLOCK_K]
                    acc += x_log[:, :, None] * w_val[None, None, :]

    bias = tl.load(b_ptr + oc)
    acc += bias[None, None, :]

    for n in range(N):
        out_off = n * OUT_C * H * W + oc[None, None, :] * (H * W) + spatial_off[:, :, None]
        tl.store(out_ptr + out_off, acc, mask=out_mask[:, :, None])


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
        bias = self.conv2d.bias if self.has_bias else None

        N, C, H, W = x.shape
        K = self.out_channels
        Kh, Kw = self.kernel_size
        pt_h, pt_w = self.padding

        out = torch.empty((N, K, H, W), device=x.device, dtype=torch.float32)

        BLOCK_H = 4
        BLOCK_W = 4
        BLOCK_K = 16
        grid = ((H // BLOCK_H) * (W // BLOCK_W) * (K // BLOCK_K),)

        _conv2d_log_kernel[grid](
            x, weight, bias, out,
            H, W, N, C, K,
            Kh, Kw,
            pt_h, pt_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            BLOCK_K=BLOCK_K, OUT_C=K,
            num_warps=4,
        )
        return out
