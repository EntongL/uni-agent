import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    N, H, W,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sh, sw,
    dh, dw,
    ph, pw,
    oh, ow,
    C: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % ow
    n = pid // ow

    oh0 = o // oh
    ow0 = o % oh

    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    x_stride_c = H * W
    x_stride_h = W

    BIG = 3.4028234663852886e38
    acc = BIG

    for c in tl.static_range(C):
        xbase = x_ptr + n * (C * H * W) + c * x_stride_c
        for ii in tl.static_range(kh):
            ih_i = h0 + ii * dh
            if (ih_i >= 0) and (ih_i < H):
                row = xbase + ih_i * x_stride_h
                for jj in tl.static_range(kw):
                    iw_j = w0 + jj * dw
                    if (iw_j >= 0) and (iw_j < W):
                        v = tl.load(row + iw_j)
                        acc = tl.where(v < acc, v, acc)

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
        )
        return out
