import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, Cin, C,
    Hin, Win,
    Hout, Wout,
    KH, KW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_CIN: tl.constexpr,
):
    n = tl.program_id(0)
    h0 = tl.program_id(1)
    w0 = tl.program_id(2)
    co = tl.program_id(3)

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for kh in tl.static_range(KH):
        for kw in tl.static_range(KW):
            h_in = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
            w_in = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
            hmask = (h_in < Hout) & (h_in >= kh)
            wmask = (w_in < Wout) & (w_in >= kw)
            mask = hmask[:, None] & wmask[None, :]

            # deconv: out(h,w) = sum_cin,kh,kw w[co,cin,kh,kw] * x[cin, h - kh, w - kw]
            cin = tl.arange(0, BLOCK_CIN)
            xh = h_in[:, None] - kh
            xw = w_in[None, :] - kw
            xc = cin[None, None, :]
            xp = x_ptr + (n * Cin + xc) * Hin * Win + xh * Win + xw
            xv = tl.load(xp, mask=mask[:, :, None] & (xc < Cin)[None, None, :])
            wp = w_ptr + ((co * Cin + cin) * KH + kh) * KW + kw
            wv = tl.load(wp, mask=(cin < Cin)[None, :])
            acc += tl.sum(xv * wv[None, None, :], axis=2)

    # bias
    bv = tl.load(b_ptr + co)
    acc += bv

    # relu
    acc = tl.maximum(acc, 0.0)

    op = out_ptr + (n * C + co) * Hout * Wout + h_in[:, None] * Wout + w_in[None, :]
    tl.store(op, acc, mask=mask)


@triton.jit
def _maxpool_kernel(
    in_ptr, out_ptr,
    N, C,
    Hin, Win,
    Hout, Wout,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    co = tl.program_id(1)
    h0 = tl.program_id(2)
    w0 = tl.program_id(3)

    h_in = h0 * BLOCK_H * 2 + tl.arange(0, BLOCK_H * 2)
    w_in = w0 * BLOCK_W * 2 + tl.arange(0, BLOCK_W * 2)
    hmask = (h_in < Hin)[:, None]
    wmask = (w_in < Win)[None, :]
    mask = hmask & wmask

    base = in_ptr + (n * C + co) * Hin * Win
    xv = tl.load(base + h_in[:, None] * Win + w_in[None, :], mask=mask, other=-float("inf"))

    # reshape (BLOCK_H*2, BLOCK_W*2) -> (BLOCK_H, 2, BLOCK_W, 2)
    xv = tl.reshape(xv, (BLOCK_H, 2, BLOCK_W, 2))
    xv = tl.permute(xv, (0, 2, 1, 3))
    xv = tl.reshape(xv, (BLOCK_H, BLOCK_W, 4))
    pool = tl.max(xv, axis=2)

    h_out = h0 * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out = w0 * BLOCK_W + tl.arange(0, BLOCK_W)
    omask = (h_out < Hout)[:, None] & (w_out < Wout)[None, :]
    op = out_ptr + (n * C + co) * Hout * Wout + h_out[:, None] * Wout + w_out[None, :]
    tl.store(op, pool, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x):
        N, Cin, Hin, Win = x.shape
        C = self.deconv.out_channels
        KH = KW = self.deconv.kernel_size[0]
        stride = self.deconv.stride[0]
        padding = self.deconv.padding[0]
        out_pad = self.deconv.output_padding[0]

        Hout = (Hin - 1) * stride - 2 * padding + KH + out_pad
        Wout = (Win - 1) * stride - 2 * padding + KW + out_pad

        x = x.contiguous()
        w = self.deconv.weight
        b = self.deconv.bias

        # Build a direct conv2d weight from the deconv weight.
        # w_deconv[co, cin, kh, kw]; direct conv kernel K' = 2*stride - 1
        K2 = 2 * stride - 1
        w2 = torch.zeros(C, Cin, K2, K2, device=x.device, dtype=x.dtype)
        for kh in range(KH):
            for kw in range(KW):
                w2[:, :, kh * stride: kh * stride + stride, kw * stride: kw * stride + stride] = \
                    w[:, :, kh, kw]

        # conv2d with stride=stride, padding=stride-1
        inter = torch.empty(N, C, Hout, Wout, device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        BLOCK_CIN = max(triton.next_power_of_2(Cin), 1)

        grid = (N, triton.cdiv(Hout, BLOCK_H), triton.cdiv(Wout, BLOCK_W), C)
        _conv2d_kernel[grid](
            x, w2, b, inter,
            N, Cin, C,
            Hin, Win,
            Hout, Wout,
            KH, KW,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_CIN=BLOCK_CIN,
        )

        Hp = Hout // 2
        Wp = Wout // 2
        pooled = torch.empty(N, C, Hp, Wp, device=x.device, dtype=x.dtype)
        PBH = 8
        PBW = 8
        pgrid = (N, C, triton.cdiv(Hp, PBH), triton.cdiv(Wp, PBW))
        _maxpool_kernel[pgrid](
            inter, pooled,
            N, C,
            Hout, Wout,
            Hp, Wp,
            BLOCK_H=PBH,
            BLOCK_W=PBW,
        )
        return pooled
