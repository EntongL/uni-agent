import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, tl.log(x), mask=mask)


@triton.jit
def _conv_kernel(
    X, W, B, OUT,
    N, OH, OW,
    C_in, C_out,
    kh, kw,
    ph, pw,
    has_bias,
    num_w_tiles, num_h_tiles, num_c_tiles,
    BH: tl.constexpr, BW: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_nc = tl.program_id(2)

    pid_n = pid_nc // num_c_tiles
    pid_c = pid_nc % num_c_tiles

    w0 = pid_w * BW
    h0 = pid_h * BH

    w_offs = w0 + tl.arange(0, BW)
    h_offs = h0 + tl.arange(0, BH)
    c_offs = pid_c * BLOCK_OUT + tl.arange(0, BLOCK_OUT)

    w_mask = w_offs < OW
    h_mask = h_offs < OH
    c_mask = c_offs < C_out

    acc = tl.zeros((BLOCK_OUT, BH, BW), dtype=tl.float32)

    for ic in range(C_in):
        for ioh in range(kh):
            for iow in range(kw):
                ih = h_offs[None, :, None] + ioh - ph
                iw = w_offs[None, None, :] + iow - pw
                in_mask = (iw >= 0) & (iw < OW) & (ih >= 0) & (ih < OH)
                x_ptr = X + (pid_n * C_in + ic) * OH * OW + ih * OW + iw
                x_tile = tl.load(x_ptr, mask=in_mask, other=0.0)
                w_ptr = W + c_offs[:, None] * (C_in * kh * kw) + ic * (kh * kw) + ioh * kw + iow
                w_tile = tl.load(w_ptr, mask=c_mask[:, None], other=0.0)
                acc += w_tile[:, None, None] * x_tile[None, :, :]

    out_mask = c_mask[:, None, None] & h_mask[None, :, None] & w_mask[None, None, :]
    if has_bias:
        b_ptr = B + c_offs
        b_tile = tl.load(b_ptr, mask=c_mask, other=0.0)
        acc += b_tile[:, None, None]

    out_ptr = OUT + (pid_n * C_out + c_offs[:, None, None]) * OH * OW + h_offs[None, :, None] * OW + w_offs[None, None, :]
    tl.store(out_ptr, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)
        self.stride = stride
        self.padding = tuple(padding)
        self.has_bias = bool(bias)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        x = x.contiguous()
        n, c_in, h, w = x.shape
        c_out = self.out_channels
        kh, kw = self.kernel_size
        ph, pw = self.padding
        s = self.stride
        out_h = (h + 2 * ph - kh) // s + 1
        out_w = (w + 2 * pw - kw) // s + 1

        log_x = torch.empty_like(x)
        n_elem = x.numel()
        block = 4096
        grid_log = (triton.cdiv(n_elem, block),)
        _log_kernel[grid_log](x, log_x, n_elem, BLOCK=block)

        conv_w = self.conv2d.weight.detach().contiguous()
        conv_b = self.conv2d.bias.detach().contiguous() if self.has_bias else conv_w

        out = torch.empty((n, c_out, out_h, out_w), device=x.device, dtype=torch.float32)

        bh, bw = 32, 32
        block_out = 64
        num_w_tiles = triton.cdiv(out_w, bw)
        num_h_tiles = triton.cdiv(out_h, bh)
        num_c_tiles = triton.cdiv(c_out, block_out)
        grid = (num_w_tiles, num_h_tiles, n * num_c_tiles)
        _conv_kernel[grid](
            log_x, conv_w, conv_b, out,
            n, out_h, out_w,
            c_in, c_out,
            kh, kw,
            ph, pw,
            self.has_bias,
            num_w_tiles, num_h_tiles, num_c_tiles,
            BH=bh, BW=bw, BLOCK_OUT=block_out,
        )
        return out
