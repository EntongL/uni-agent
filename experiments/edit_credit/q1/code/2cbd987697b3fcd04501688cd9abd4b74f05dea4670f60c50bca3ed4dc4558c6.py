import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    X, Out,
    N, C, H, W, OH, OW,
    NEG_SLOPE,
    KKH: tl.constexpr,
    KKW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEG_INF: tl.constexpr,
):
    base = tl.program_id(0)
    step = tl.num_programs(0)

    for it in tl.range(0, tl.cdiv(N * C * OH * OW, step)):
        pid = base + it * step
        if pid < N * C * OH * OW:
            n = pid // (C * OH * OW)
            r = pid % (C * OH * OW)
            c = r // (OH * OW)
            r2 = r % (OH * OW)
            oh = r2 // OW
            ow = r2 % OW

            h0 = oh * KKH
            w0 = ow * KKW

            hh = tl.arange(0, BLOCK_H)
            ww = tl.arange(0, BLOCK_W)
            hmask = (hh < KKH)[:, None]
            wmask = (ww < KKW)[None, :]
            inmask = hmask & wmask

            sh = h0 + hh[:, None]
            sw = w0 + ww[None, :]
            xbase = X + (n * C + c) * (H * W)
            win = tl.load(xbase + sh * W + sw, mask=inmask, other=NEG_INF)

            maxv = tl.max(win, 0)  # [BLOCK_W]

            y = tl.where(maxv >= 0.0, maxv, maxv * NEG_SLOPE)
            y = tl.where(y > 0.0, y, tl.exp(y) - 1.0)

            obase = Out + (n * C + c) * (OH * OW) + (oh * OW + ww)
            tl.store(obase, y, mask=(ww < KKW))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(kernel_size)

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        OH = H - kh + 1
        OW = W - kw + 1
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(kw)
        BLOCK_H = triton.next_power_of_2(kh)
        G = 256

        _maxpool2d_leakyrelu_elu_kernel[(G,)](
            x, out, N, C, H, W, OH, OW, 0.01,
            KKH=kh, KKW=kw, BLOCK_W=BLOCK_W, BLOCK_H=BLOCK_H,
            NEG_INF=float("-inf"),
        )
        return out
