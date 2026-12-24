import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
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

    h0 = oh0 * sh - ph
    w0 = ow0 * sw - pw

    i = tl.arange(0, BLOCK_KH)
    j = tl.arange(0, BLOCK_KW)
    valid_i = i < kh
    valid_j = j < kw

    ih = h0 + i * dh          # [BLOCK_KH]
    iw = w0 + j * dw          # [BLOCK_KW]
    valid_h = (ih >= 0) & (ih < H) & valid_i
    valid_w = (iw >= 0) & (iw < W) & valid_j

    x_stride_c = H * W
    x_stride_h = W

    # out[n, c, o, i, j] ; element (c, o, i, j)
    out_stride_j = 1
    out_stride_i = kw
    out_stride_o = kh * kw
    out_stride_c = oh * out_stride_o
    out_stride_n = C * out_stride_c

    base = out_ptr + n * out_stride_n + o * out_stride_o
    for c in tl.static_range(C):
        ob = base + c * out_stride_c
        col = w0 + j * dw
        in_w = (col >= 0) & (col < W) & valid_j
        row_off = ih * x_stride_h
        xbase = x_ptr + n * (C * H * W) + c * x_stride_c
        vals = tl.load(xbase + row_off[:, None] + col[None, :],
                       mask=valid_h[:, None] & in_w[None, :],
                       other=0.0)
        # store vals[i, j] to out[..., o, i, j] = ob + i*kw + j
        out_off = i[:, None] * out_stride_i + j[None, :]
        tl.store(ob + out_off, vals,
                 mask=valid_i[:, None] & valid_j[None, :])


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

        # full unfold output, same shape/dtype/layout as nn.Unfold
        out = torch.empty((N, C, oh * ow, kw * kh), device=x.device, dtype=x.dtype)

        BLOCK_KH = triton.next_power_of_2(kh)
        BLOCK_KW = triton.next_power_of_2(kw)

        grid = (N * ow,)
        _unfold_kernel[grid](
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
