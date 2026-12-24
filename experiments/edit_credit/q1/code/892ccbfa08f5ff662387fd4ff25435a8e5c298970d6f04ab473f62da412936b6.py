import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_pad_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OC,
    KH, KW,
    PH, PW,
    NEG_SLOPE,
    H_C, W_C,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid: (num_programs, N, OC).  num_programs is a fixed launch size (<=256).
    # Each program handles 2D spatial tiles of BLOCK_M x BLOCK_N for one
    # (n, oc) output channel, looping over tiles with tl.num_programs(0).
    n = tl.program_id(1)
    oc = tl.program_id(2)
    num_progs = tl.num_programs(0)

    tiles_m = (H_C + BLOCK_M - 1) // BLOCK_M
    tiles_n = (W_C + BLOCK_N - 1) // BLOCK_N
    total_tiles = tiles_m * tiles_n

    m0 = 0
    while m0 < total_tiles:
        t = tl.program_id(0) + m0
        t = tl.minimum(t, total_tiles - 1)

        tm = t // tiles_n
        tn = t % tiles_n
        h0 = tm * BLOCK_M
        w0 = tn * BLOCK_N

        h_off = h0 + tl.arange(0, BLOCK_M)
        w_off = w0 + tl.arange(0, BLOCK_N)
        h2d = h_off[:, None]
        w2d = w_off[None, :]
        valid = (h2d < H_C) & (w2d < W_C)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for kh in range(KH):
            for kw in range(KW):
                for cin in range(C):
                    sh = h2d + kh - PH
                    sw = w2d + kw - PW
                    xmask = valid & (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
                    # input offset: ((n*C + cin)*H + sh)*W + sw
                    xin = ((n * C + cin) * H + sh) * W + sw
                    xv = tl.load(x_ptr + xin, mask=xmask, other=0.0).to(tl.float32)
                    # weight offset: ((oc*KH + kh)*KW + kw)*C + cin
                    woff = ((oc * KH + kh) * KW + kw) * C + cin
                    wv = tl.load(w_ptr + woff)
                    acc += xv * wv

        bval = tl.load(b_ptr + oc)
        acc = acc + bval
        acc = tl.where(acc < 0, acc * NEG_SLOPE, acc)

        # ConstantPad1d (0,1): output width W_OUT = W_C + 1.
        #   w_out in [0, W_C)  -> value at w
        #   w_out == W_C       -> 0.0
        out_w = w2d
        pad_mask = valid & (out_w < W_C)
        out_off = ((n * OC + oc) * H_C + h2d) * (W_C + 1) + out_w
        tl.store(out_ptr + out_off, acc, mask=pad_mask)
        # pad column (w_out == W_C)
        out_pad_off = ((n * OC + oc) * H_C + h2d) * (W_C + 1) + W_C
        tl.store(out_ptr + out_pad_off,
                 tl.zeros([BLOCK_M, 1], dtype=tl.float32),
                 mask=(h2d < H_C))
        m0 += num_progs


@triton.jit
def _bias_add_kernel(
    out_ptr, bias_ptr, OC, total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    oc = off % OC
    val = tl.load(out_ptr + off, mask=mask, other=0.0)
    bv = tl.load(bias_ptr + oc, mask=mask, other=0.0)
    tl.store(out_ptr + off, val + bv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, bias_shape, negative_slope):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.ph, self.pw = padding
        self.negative_slope = negative_slope
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        self.pad = nn.ConstantPad1d(padding=(0, 1), value=0.0)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        OC = self.out_channels
        H_C = H + 2 * self.ph
        W_C = W + 2 * self.pw
        dev = x.device
        x = x.contiguous()
        w = self.conv.weight
        b = self.conv.bias

        out = torch.empty((N, OC, H_C, W_C + 1), device=dev, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        tiles_m = triton.cdiv(H_C, BLOCK_M)
        tiles_n = triton.cdiv(W_C, BLOCK_N)
        total_tiles = tiles_m * tiles_n
        num_progs = min(256, total_tiles)
        grid = (num_progs, N, OC)
        _conv_leaky_pad_kernel[grid](
            x, w, b, out,
            N, C, H, W, OC,
            self.kh, self.kw,
            self.ph, self.pw,
            self.negative_slope,
            H_C, W_C,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=8,
        )
        total = out.numel()
        BLOCK = 1024
        _bias_add_kernel[(triton.cdiv(total, BLOCK),)](
            out, self.bias, OC, total, BLOCK=BLOCK, num_warps=4,
        )
        return out
