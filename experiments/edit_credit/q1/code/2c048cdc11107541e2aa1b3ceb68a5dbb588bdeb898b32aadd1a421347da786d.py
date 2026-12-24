import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_isinf_kernel(
    x_ptr,
    y_ptr,
    C,
    H,
    W,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # MaxPool2d followed by isinf, producing a float (0.0/1.0) tensor of
    # shape (B, C, Hout, Wout).  One program handles one (n, c, h) output
    # row and loops over the output width in BLOCK-sized tiles.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    Hout = (H + 2 * PH - KH) // SH + 1
    Wout = (W + 2 * PW - KW) // SW + 1
    rows = C * Hout
    rows_per_prog = tl.cdiv(rows, nprogs)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, rows)

    w = tl.arange(0, BLOCK)
    # kh/kw cover the max pool window (small), padded to power of two.
    kh = tl.arange(0, 4)
    kw = tl.arange(0, 4)
    khm = (kh < KH)
    kwm = (kw < KW)
    km = khm[:, None] & kwm[None, :]

    for r in range(row_start, row_end):
        c = r // Hout
        h = r % Hout
        h_in = h * SH - PH
        for w0 in range(0, Wout, BLOCK):
            w_in = w0 + w
            base = x_ptr + ((0 * H + h_in) * W)
            # gather the max over the (KH x KW) window for each w in the tile
            acc = tl.full([BLOCK], float("-inf"), tl.float32)
            for kh_i in range(0, KH):
                hh = h_in + kh_i
                rowmask = (hh >= 0) & (hh < H)
                row_off = hh * W
                for kw_i in range(0, KW):
                    ww = w_in + kw_i
                    colmask = (ww >= 0) & (ww < W)
                    m = rowmask & colmask
                    val = tl.load(base + row_off + ww, mask=m, other=float("-inf"))
                    acc = tl.maximum(acc, val)
            y = tl.where(tl.isinf(acc), 1.0, 0.0)
            yoff = ((0 * C + c) * Hout + h) * Wout + w0 + w
            tl.store(y_ptr + yoff, y, mask=(w0 + w) < Wout)


@triton.jit
def _conv3x3_kernel(
    y_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    O,
    BLOCK: tl.constexpr,
):
    # 3x3 conv with padding=1: out[b, o, h, w] = sum_c sum_{kh,kw} y[b,c,h+kh-1,w+kw-1]*w[o,c,kh,kw] + b[o]
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    total = B * O * H * W
    per_prog = tl.cdiv(total, nprogs)
    start = pid * per_prog
    end = tl.minimum(start + per_prog, total)

    for idx in range(start, end):
        w_i = idx % W
        tmp = idx // W
        h_i = tmp % H
        tmp = tmp // H
        o_i = tmp % O
        b_i = tmp // O

        acc = tl.load(b_ptr + o_i)
        for c in range(0, C):
            ybase = y_ptr + ((b_i * C + c) * H + h_i - 1) * W + (w_i - 1)
            for kh in range(0, 3):
                hh = h_i - 1 + kh
                hhm = (hh >= 0) & (hh < H)
                for kw in range(0, 3):
                    ww = w_i - 1 + kw
                    wwm = (ww >= 0) & (ww < W)
                    m = hhm & wwm
                    yv = tl.load(ybase + (kh * W + kw), mask=m, other=0.0)
                    wv = tl.load(w_ptr + ((o_i * C + c) * 3 + kh) * 3 + kw)
                    acc += yv * wv
        tl.store(out_ptr + idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, max_pool_kernel_size, max_pool_stride, max_pool_padding, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.max_pool_kernel_size = tuple(max_pool_kernel_size)
        self.max_pool_stride = tuple(max_pool_stride)
        self.max_pool_padding = tuple(max_pool_padding)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.max_pool_kernel_size
        sh, sw = self.max_pool_stride
        ph, pw = self.max_pool_padding
        Hout = (H + 2 * ph - kh) // sh + 1
        Wout = (W + 2 * pw - kw) // sw + 1

        y = torch.empty((B, C, Hout, Wout), dtype=torch.float32, device=x.device)
        grid = (256,)
        _maxpool_isinf_kernel[grid](
            x, y, C, H, W,
            KH=kh, KW=kw, SH=sh, SW=sw, PH=ph, PW=pw,
            BLOCK=128,
        )

        out = torch.empty((B, self.out_channels, Hout, Wout), dtype=torch.float32, device=x.device)
        _conv3x3_kernel[grid](
            y, self.conv.weight, self.conv.bias, out,
            B, C, Hout, Wout, self.out_channels,
            BLOCK=1,
        )
        return out
