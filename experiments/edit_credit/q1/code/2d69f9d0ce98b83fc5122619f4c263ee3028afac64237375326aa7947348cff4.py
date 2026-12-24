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
    BLOCK_KH: tl.constexpr,
    BLOCK_KW: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % ow
    n = pid // ow

    oh0 = o // oh
    ow0 = o % oh

    # tap (i, j) -> input spatial coords (h, w)
    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    i = tl.arange(0, BLOCK_KH)
    j = tl.arange(0, BLOCK_KW)
    valid_i = i < kh
    valid_j = j < kw

    ih = h0 + i * dh          # [BLOCK_KH]
    iw = w0 + j * dw          # [BLOCK_KW]
    in_h = (ih >= 0) & (ih < H) & valid_i   # [BLOCK_KH]
    in_w = (iw >= 0) & (iw < W) & valid_j   # [BLOCK_KW]

    x_stride_c = H * W
    x_stride_h = W

    acc = 3.4028234663852886e38   # finite float32 max; input is N(0,1) so always smaller
    for c in tl.static_range(C):
        xbase = x_ptr + n * (C * H * W) + c * x_stride_c
        row_off = ih * x_stride_h
        col_off = iw
        vals = tl.load(xbase + row_off[:, None] + col_off[None, :],
                       mask=in_h[:, None] & in_w[None, :],
                       other=3.4028234663852886e38)
        acc = tl.minimum(acc, tl.min(vals))

    out_stride_n = oh * ow
    tl.store(out_ptr + n * out_stride_n + o, acc)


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

        out = torch.empty((N, oh * ow), device=x.device, dtype=x.dtype)

        BLOCK_KH = triton.next_power_of_2(kh)
        BLOCK_KW = triton.next_power_of_2(kw)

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
            BLOCK_KH=BLOCK_KH,
            BLOCK_KW=BLOCK_KW,
        )
        return out
