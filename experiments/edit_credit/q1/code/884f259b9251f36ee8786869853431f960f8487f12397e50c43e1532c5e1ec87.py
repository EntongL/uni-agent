import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_leaky_pad_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    N, C, H, W, OC,
    KH, KW,
    PH, PW,
    NEG_SLOPE,
    N_C, H_C, W_C,
    BLOCK_M: tl.constexpr,
):
    # One program handles a block of M spatial (h, w) positions for a single
    # (n, oc) output channel.
    pid = tl.program_id(0)
    m = pid * BLOCK_M
    n = tl.program_id(1)
    oc = tl.program_id(2)

    h = m // W_C
    w = m % W_C
    m_off = tl.arange(0, BLOCK_M)
    valid = m_off < N_C
    h = h + tl.zeros_like(m_off)  # h, w are scalar per program
    w = w + tl.zeros_like(m_off)

    acc = tl.zeros([BLOCK_M], dtype=tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            for cin in tl.static_range(C):
                sh = h + kh - PH
                sw = w + kw - PW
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
    #   w_out in [0, W_C)  -> input w
    #   w_out == W_C       -> 0.0
    out_w = w
    pad_mask = valid & (out_w < W_C)
    # output offset: ((n*OC + oc)*H_C + h)*W_OUT + out_w
    out_off = ((n * OC + oc) * H_C + h) * (W_C + 1) + out_w
    tl.store(out_ptr + out_off, acc, mask=pad_mask)
    # pad column
    out_pad_off = ((n * OC + oc) * H_C + h) * (W_C + 1) + W_C
    tl.store(out_ptr + out_pad_off, tl.zeros([BLOCK_M], dtype=tl.float32),
             mask=valid)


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
        bias = self.bias

        out = torch.empty((N, OC, H_C, W_C + 1), device=dev, dtype=x.dtype)
        BLOCK_M = 16
        n_c = H_C * W_C
        grid = (triton.cdiv(n_c, BLOCK_M), N, OC)
        _conv_leaky_pad_kernel[grid](
            x, w, b, bias, out,
            N, C, H, W, OC,
            self.kh, self.kw,
            self.ph, self.pw,
            self.negative_slope,
            n_c, H_C, W_C,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        total = out.numel()
        BLOCK = 1024
        _bias_add_kernel[(triton.cdiv(total, BLOCK),)](
            out, bias, OC, total, BLOCK=BLOCK, num_warps=4,
        )
        return out
