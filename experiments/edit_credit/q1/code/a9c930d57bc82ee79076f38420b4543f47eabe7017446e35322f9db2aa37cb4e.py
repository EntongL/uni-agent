import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(x), mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n, in_ch, H, W, OH, OW, out_ch,
    kh, kw, ph, pw, sh, sw,
    BLOCK_O: tl.constexpr,
    IN_CH: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
):
    # Each program computes one output-channel block (BLOCK_O) for one image.
    # Direct convolution: scalar taps, no tl.dot (avoids dot min-size and
    # make_shape_compatible issues).  inplane/outplane computed as explicit
    # integers to avoid any off-by-one in strides.
    pid_n = tl.program_id(0)
    pid_oc = tl.program_id(1)

    inplane = H * W
    outplane = OH * OW

    oc_start = pid_oc * BLOCK_O
    oc_idx = oc_start + tl.arange(0, BLOCK_O)
    oc_valid = oc_idx < out_ch
    bias = tl.load(b_ptr + oc_idx, mask=oc_valid, other=0.0)

    for s in range(0, outplane):
        oh = s // OW
        ow = s % OW
        row = tl.zeros((BLOCK_O,), dtype=tl.float32)
        for ic in range(0, IN_CH):
            xch_base = x_ptr + (pid_n * IN_CH + ic) * inplane
            for ky in range(0, KH):
                for kx in range(0, KW):
                    y0 = oh * sh - ph + ky
                    if (y0 >= 0) & (y0 < H):
                        for x0 in range(0, OW):
                            x0c = ow * sw - pw + kx
                            if (x0c >= 0) & (x0c < W):
                                xv = tl.load(xch_base + y0 * W + x0c)
                                wv = tl.load(
                                    w_ptr + (oc_idx * KH + ky) * KW + kx
                                )
                                row += xv * wv
        row += bias
        tl.store(
            out_ptr + (pid_n * out_ch + oc_idx) * outplane + s,
            row,
            mask=oc_valid,
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        n, in_ch, H, W = x.shape
        out_ch = self.conv2d.out_channels
        kh, kw = self.conv2d.kernel_size
        st = self.conv2d.stride if isinstance(self.conv2d.stride, tuple) else (self.conv2d.stride, self.conv2d.stride)
        pad = self.conv2d.padding if isinstance(self.conv2d.padding, tuple) else (self.conv2d.padding, self.conv2d.padding)
        ph, pw = pad
        sh, sw = st
        OH = (H + 2 * ph - kh) // sh + 1
        OW = (W + 2 * pw - kw) // sw + 1

        logx = torch.empty_like(x)
        n_elements = x.numel()
        log_block = 4096
        _log_kernel[(triton.cdiv(n_elements, log_block),)](x, logx, n_elements, BLOCK=log_block)

        out = torch.empty(n, out_ch, OH, OW, device=x.device, dtype=torch.float32)

        block_o = 32
        grid = (n, triton.cdiv(out_ch, block_o))
        _conv2d_kernel[grid](
            logx, self.conv2d.weight, self.conv2d.bias, out,
            n, in_ch, H, W, OH, OW, out_ch,
            kh, kw, ph, pw, sh, sw,
            BLOCK_O=block_o, IN_CH=in_ch, KH=kh, KW=kw,
        )
        return out
