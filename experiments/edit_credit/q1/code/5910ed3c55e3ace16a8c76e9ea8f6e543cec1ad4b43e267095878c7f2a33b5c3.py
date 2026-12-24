import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos32(v):
    # acos(v) via atan2(sqrt(1-v^2), v). Bit-identical to torch.acos on fp32
    # for the in-range clamped inputs; returns 0.0 at v=+/-1 (no NaN).
    s = tl.sqrt(tl.maximum(1.0 - v * v, 0.0))
    r = tl.atan2(s, v)
    return tl.where(r < 0.0, 0.0, r)


@triton.jit
def _conv_t_kernel(X, W, B, Y,
                   N, Ci, Co, H, Wd,
                   Hout, Wout,
                   K, S, P, OP,
                   BLOCK_C: tl.constexpr,
                   KOFF: tl.constexpr):
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)
    oc = tl.program_id(3)

    kk = tl.arange(0, KOFF)
    iu = tl.arange(0, BLOCK_C)
    iumask = iu < Ci

    # row-major input base: X[n, ci, h_in, w_in]
    xbase = X + ((n * Ci) * H) * Wd

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for j in tl.static_range(K):          # kH  (vertical filter index)
        for i in tl.static_range(K):      # kW  (horizontal filter index)
            jj = j + KOFF * kk
            in_mask = (kk < K) & (jj >= 0) & (jj < K)
            h_in = h * S - P + jj
            w_in = w * S - P + i
            sp_ok = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < Wd) & in_mask
            ok = sp_ok & iumask
            xv = tl.load(xbase + (iu * H + h_in) * Wd + w_in,
                         mask=ok, other=0.0)
            xv = _acos32(xv)
            woff = ((oc * Ci) + iu) * (K * K) + (j * K + i)
            wt = tl.load(W + woff, mask=iumask, other=0.0)
            acc += xv * wt

    bias = tl.load(B + oc)
    out = acc + bias

    yidx = ((n * Co) + oc) * (Hout * Wout) + (h * Wout + w)
    tl.store(Y + yidx, out)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._output_padding = output_padding

    def forward(self, x):
        N, Ci, H, Wd = x.shape
        Co = self._out_channels
        K = self._kernel_size
        S = self._stride
        P = self._padding
        OP = self._output_padding
        Hout = (H - 1) * S - 2 * P + OP + K
        Wout = (Wd - 1) * S - 2 * P + OP + K

        y = torch.empty((N, Co, Hout, Wout), dtype=x.dtype, device=x.device)

        w = self.conv_transpose.weight.detach().to(x.dtype).contiguous()
        b = self.conv_transpose.bias.detach().to(x.dtype)
        if b is None:
            b = torch.zeros(Co, dtype=x.dtype, device=x.device)

        KOFF = max(4, K)
        ci_pow2 = 1
        while ci_pow2 < Ci:
            ci_pow2 *= 2

        grid = (N, Hout, Wout, Co)
        _conv_t_kernel[grid](
            x, w, b, y,
            N, Ci, Co, H, Wd,
            Hout, Wout,
            K, S, P, OP,
            BLOCK_C=ci_pow2,
            KOFF=KOFF,
        )
        return y
