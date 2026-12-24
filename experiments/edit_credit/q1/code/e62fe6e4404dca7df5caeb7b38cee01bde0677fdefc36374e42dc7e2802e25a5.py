import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    H, W,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sh, sw,
    dh, dw,
    ph, pw,
    oh, ow,
    C: tl.constexpr,
):
    # one program per (n, L) output position; L in [0, C*oh*ow)
    # out[n, L] = min over channels c and over the (padded) receptive field
    # at position (oh0, ow0) == reference torch.min(nn.Unfold(x), dim=1)[0]
    p = tl.program_id(0)
    L = p % (C * oh * ow)
    n = p // (C * oh * ow)

    c = L // (oh * ow)
    r = L % (oh * ow)
    oh0 = r // ow
    ow0 = r % ow

    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    x_stride_c = H * W
    x_stride_h = W

    BIG = 3.4028234663852886e38
    acc = BIG

    for cc in tl.static_range(C):
        xbase = x_ptr + n * (C * x_stride_c) + cc * x_stride_c
        for ii in tl.static_range(kh):
            ih_i = h0 + ii * dh
            if (ih_i >= 0) and (ih_i < H):
                row = xbase + ih_i * x_stride_h
                for jj in tl.static_range(kw):
                    iw_j = w0 + jj * dw
                    if (iw_j >= 0) and (iw_j < W):
                        v = tl.load(row + iw_j)
                        acc = tl.where(v < acc, v, acc)

    tl.store(out_ptr + p, acc)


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
        L = C * oh * ow

        out = torch.empty((N, L), device=x.device, dtype=x.dtype)

        # grid = N*L (<= 65535 for the fixed problem sizes); no min() wrap
        grid = (N * L,)
        _unfold_min_kernel[grid](
            x, out,
            H, W,
            kh, kw,
            sh, sw,
            dh, dw,
            ph, pw,
            oh, ow,
            C=C,
        )
        return out
