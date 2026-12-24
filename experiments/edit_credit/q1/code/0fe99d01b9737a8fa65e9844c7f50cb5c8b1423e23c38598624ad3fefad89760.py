import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    N, H, W,
    kh, kw,
    sh, sw,
    dh, dw,
    ph, pw,
    oh, ow,
    C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % ow
    n = pid // ow

    oh0 = o // oh
    ow0 = o % oh

    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    i = tl.arange(0, BLOCK_H)
    j = tl.arange(0, BLOCK_W)
    valid_i = i < kh
    valid_j = j < kw

    ih = h0 + i * dh          # [BLOCK_H]
    iw = w0 + j * dw          # [BLOCK_W]
    valid_h = (ih >= 0) & (ih < H) & valid_i   # [BLOCK_H]
    valid_w = (iw >= 0) & (iw < W) & valid_j   # [BLOCK_W]

    x_stride_c = H * W
    x_stride_h = W
    out_stride_c = oh * ow
    out_stride_n = C * oh * ow

    acc = float('inf')

    for c in tl.static_range(C):
        base = x_ptr + n * (C * H * W) + c * x_stride_c
        col = w0 + j * dw                       # [BLOCK_W]
        in_w = (col >= 0) & (col < W) & valid_j  # [BLOCK_W]
        # vector load across the kh kernel rows for this channel: [BLOCK_H, BLOCK_W]
        row_off = ih * x_stride_h               # [BLOCK_H]
        vals = tl.load(base + row_off[:, None] + col[None, :],
                       mask=valid_h[:, None] & in_w[None, :],
                       other=float('inf'))
        acc = tl.minimum(acc, tl.min(vals))

    optr = out_ptr + n * out_stride_n + o
    for c in tl.static_range(C):
        tl.store(optr + c * out_stride_c, acc)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        kh, kw = int(kernel_size[0]), int(kernel_size[1])
        dh, dw = int(dilation[0]), int(dilation[1])
        ph, pw = int(padding[0]), int(padding[1])
        sh, sw = int(stride[0]), int(stride[1])
        self.kh, self.kw = kh, kw
        self.dh, self.dw = dh, dw
        self.ph, self.pw = ph, pw
        self.sh, self.sw = sh, sw

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        dh, dw = self.dh, self.dw
        ph, pw = self.ph, self.pw
        sh, sw = self.sh, self.sw

        oh = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1

        out = torch.empty((N, C, oh * ow, ow), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(kh)
        BLOCK_W = triton.next_power_of_2(kw)

        grid = (N * ow,)
        _unfold_min_kernel[grid](
            x, out,
            N, H, W,
            kh, kw,
            sh, sw,
            dh, dw,
            ph, pw,
            oh, ow,
            C=C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
