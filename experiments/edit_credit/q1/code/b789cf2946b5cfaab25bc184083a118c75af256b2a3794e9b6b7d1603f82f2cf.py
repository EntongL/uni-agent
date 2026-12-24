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
    y = tl.log(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _conv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_ch, height, width, out_h, out_w,
    kh, kw, ph, pw, stride,
    out_ch,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
    IN_CH: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_n = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h_offs = h0 + tl.arange(0, BLOCK_H)
    w_offs = w0 + tl.arange(0, BLOCK_W)
    h_mask = h_offs < out_h
    w_mask = w_offs < out_w

    # Load all input channel tiles for this (h, w) block.
    # For each (ic, ky, kx) we need a (BLOCK_H, BLOCK_W) tile.
    # Load them one at a time to keep local memory small.
    for oc in range(0, out_ch):
        w_base = w_ptr + oc * kh * kw * IN_CH
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for ic in range(0, IN_CH):
            for ky in range(0, kh):
                for kx in range(0, kw):
                    sh = h0 + (ky - ph) * stride
                    sw = w0 + (kx - pw) * stride
                    sh_offs = sh + h_offs
                    sw_offs = sw + w_offs
                    x_mask = (
                        (sh_offs >= 0) & (sh_offs < height)
                        & (sw_offs >= 0) & (sw_offs < width)
                        & h_mask[:, None] & w_mask[None, :]
                    )
                    x = tl.load(
                        x_ptr + (pid_n * IN_CH + ic) * height * width
                        + sh_offs[:, None] * width + sw_offs[None, :],
                        mask=x_mask, other=0.0,
                    )
                    wval = tl.load(w_base + (ic * kh + ky) * kw + kx)
                    acc += x * wval
        bval = tl.load(b_ptr + oc)
        acc += bval
        tl.store(
            out_ptr + ((pid_n * out_ch + oc) * out_h + h_offs[:, None]) * out_w
            + w_offs[None, :],
            acc,
            mask=h_mask[:, None] & w_mask[None, :],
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
        n, in_ch, height, width = x.shape
        out_ch = self.conv2d.out_channels
        kh, kw = self.conv2d.kernel_size
        st = self.conv2d.stride if isinstance(self.conv2d.stride, tuple) else (self.conv2d.stride, self.conv2d.stride)
        pad = self.conv2d.padding if isinstance(self.conv2d.padding, tuple) else (self.conv2d.padding, self.conv2d.padding)
        ph, pw = pad
        sh, sw = st
        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (width + 2 * pw - kw) // sw + 1

        logx = torch.empty_like(x)
        n_elements = x.numel()
        log_block = 4096
        grid_log = (triton.cdiv(n_elements, log_block),)
        _log_kernel[grid_log](x, logx, n_elements, BLOCK=log_block)

        out = torch.empty(n, out_ch, out_h, out_w, device=x.device, dtype=torch.float32)

        bh, bw = 16, 16
        grid = (
            triton.cdiv(out_h, bh),
            triton.cdiv(out_w, bw),
            n,
        )
        _conv_kernel[grid](
            logx, self.conv2d.weight, self.conv2d.bias, out,
            n, in_ch, height, width, out_h, out_w,
            kh, kw, ph, pw, sh,
            out_ch,
            BLOCK_H=bh, BLOCK_W=bw,
            IN_CH=in_ch,
        )
        return out
