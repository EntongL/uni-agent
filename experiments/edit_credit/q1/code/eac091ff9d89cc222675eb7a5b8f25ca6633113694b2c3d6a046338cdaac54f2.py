import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_log_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    H, W, N, C, K,
    Hs, Ws, Kh, Kw,
    pt_h, pt_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    OUT_C: tl.constexpr,
):
    pid = tl.program_id(0)
    h0 = pid * BLOCK_H
    w0 = (pid // (H // BLOCK_H)) * BLOCK_W

    # output pixel block
    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    oh_mask = oh < H
    ow_mask = ow < W

    # gather input rows for each kernel row
    acc = tl.zeros((BLOCK_H, BLOCK_W, OUT_C), dtype=tl.float32)
    for kh in range(Kh):
        for kw in range(Kw):
            # input pixel location
            ih = oh + kh - pt_h
            iw = ow + kw - pt_w
            # load input block [C, BLOCK_H, BLOCK_W] for this kernel tap
            for c0 in range(0, C, BLOCK_C):
                c = c0 + tl.arange(0, BLOCK_C)
                # x is [N, C, H, W]; we only handle batch 0 tile via N loop below
                for n in range(N):
                    x_val = tl.load(
                        x_ptr + n * C * H * W
                        + c * H * W
                        + ih[:, None] * W
                        + iw[None, :],
                        mask=(oh_mask[:, None] & ow_mask[None, :]) & (c[None, None] < C),
                        other=0.0,
                    )
                    # log of input
                    x_log = tl.log(x_val)  # [BLOCK_H, BLOCK_W, BLOCK_C]
                    # weight for this tap: w[k, c, kh, kw] -> [BLOCK_C, OUT_C]
                    w_val = tl.load(
                        w_ptr + (kh * Kw + kw) * C * OUT_C
                        + c[:, None] * OUT_C
                        + tl.arange(0, OUT_C)[None, :],
                        mask=(c[:, None] < C),
                        other=0.0,
                    )
                    # accumulate: sum over C of x_log * w
                    # x_log: [BH, BW, BC]; w_val: [BC, OUT_C]
                    contrib = tl.sum(x_log * w_val[None, :, :], axis=2)  # [BH, BW, OUT_C]
                    acc += contrib

    # add bias
    bias = tl.load(b_ptr + tl.arange(0, OUT_C))
    acc += bias[None, None, :]

    # store out [N, K, H, W]
    for n in range(N):
        tl.store(
            out_ptr + n * OUT_C * H * W
            + tl.arange(0, OUT_C)[None, None, :] * H * W
            + oh[:, None, None] * W
            + ow[None, :, None],
            acc,
            mask=(oh_mask[:, None, None] & ow_mask[None, :, None]),
        )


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
        # x: [N, C, H, W]
        weight = self.conv2d.weight  # [K, C, Kh, Kw]
        bias = self.conv2d.bias if self.has_bias else None

        N, C, H, W = x.shape
        K = self.out_channels
        Kh, Kw = self.kernel_size
        pt_h, pt_w = self.padding
        Hs, Ws = self.stride

        out = torch.empty((N, K, H, W), device=x.device, dtype=torch.float32)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = ((H // BLOCK_H) * (W // BLOCK_W),)

        _conv2d_log_kernel[grid](
            x, weight, bias, out,
            H, W, N, C, K,
            Hs, Ws, Kh, Kw,
            pt_h, pt_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            BLOCK_K=1, BLOCK_C=3, OUT_C=K,
            num_warps=4,
        )
        return out
