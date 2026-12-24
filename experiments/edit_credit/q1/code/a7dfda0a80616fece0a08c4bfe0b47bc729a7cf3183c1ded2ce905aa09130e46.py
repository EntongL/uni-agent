import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw, sh, sw, dh, dw, ph, pw,
    oh, ow,
):
    # one program per (n, oh0, ow0); grid = N*oh*ow (<= 65535, independent of C)
    p = tl.program_id(0)
    oh0 = p % oh
    q = p // oh
    ow0 = q % ow
    n = p // (oh * ow)

    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    xch = H * W            # per-channel plane size
    xbase = n * (C * xch)  # channel-0 base for this batch element
    BIG = 3.4028234663852886e38
    acc = BIG

    # min over channels and over the (padded) receptive field at (oh0, ow0)
    for cc in range(C):
        xchb = xbase + cc * xch
        for ii in range(kh):
            ih = h0 + ii * dh
            if (ih >= 0) and (ih < H):
                row = xchb + ih * W
                for jj in range(kw):
                    iw = w0 + jj * dw
                    if (iw >= 0) and (iw < W):
                        v = tl.load(row + iw)
                        acc = tl.where(v < acc, v, acc)

    # write the per-position min to every channel column of this position:
    # out[n, L=c*oh*ow + oh0*ow + ow0, c] == out_flat[n*C*oh*ow + c*oh*ow + oh0*ow + ow0]
    nbase = n * (C * oh * ow)
    for cc in range(C):
        tl.store(out_ptr + nbase + cc * oh * ow + oh0 * ow + ow0, acc)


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

        out = torch.empty((N, C * oh * ow), device=x.device, dtype=x.dtype)

        grid = (N * oh * ow,)
        _unfold_min_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw, sh, sw, dh, dw, ph, pw,
            oh, ow,
        )
        return out
