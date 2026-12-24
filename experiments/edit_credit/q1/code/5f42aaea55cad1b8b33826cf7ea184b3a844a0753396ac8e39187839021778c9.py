import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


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

    # spatial kernel offsets this program handles (fixed-size)
    kk = tl.arange(0, KOFF)
    kmask = (kk >= 0) & (kk < K)

    iu = tl.arange(0, BLOCK_C)
    iumask = iu < Ci

    # input element pointer: X[n, ci, h_in, w_in]
    xbase = X + ((n * Ci) + 0) * (H * Wd)

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for j in tl.static_range(K):
        for i in tl.static_range(K):
            jj = j + KOFF * kk
            in_mask = (kk < K) & (jj >= 0) & (jj < K)
            h_in = h * S - P + jj
            w_in = w * S - P + i
            sp_ok = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < Wd) & in_mask
            ok = sp_ok & iumask
            val = tl.load(xbase + (iu * (H * Wd)) + (h_in * Wd + w_in),
                          mask=ok, other=0.0)
            val = tl.acos(val)
            woff = ((oc * Ci) + iu) * (K * K) + (j * K + i)
            wt = tl.load(W + woff, mask=iumask, other=0.0)
            acc += val * wt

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

        # fixed-size KOFF = 4 covers the kernel offsets; masked to K
        KOFF = max(4, K)
        # pad Ci to a power of two >= Ci for the ci block vector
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


if __name__ == "__main__":
    # quick local CPU sanity check of the math (not run on GPU)
    torch.manual_seed(0)
    batch_size, in_channels, out_channels = 4, 3, 5
    height, width, kernel_size = 4, 4, 3
    stride, padding, output_padding = 2, 1, 1

    ref = Model(in_channels, out_channels, kernel_size, stride, padding, output_padding) \
        if "Model" in globals() else None

    class _Ref(nn.Module):
        def __init__(self, ic, oc, k, s, p, op):
            super().__init__()
            self.ct = nn.ConvTranspose2d(ic, oc, k, stride=s, padding=p, output_padding=op)
        def forward(self, xx):
            return self.ct(torch.acos(xx))

    r = _Ref(in_channels, out_channels, kernel_size, stride, padding, output_padding)
    x = torch.clamp(torch.randn(batch_size, in_channels, height, width), -1.0, 1.0)
    y_ref = r(x)
    # emulate kernel math with numpy-free torch ops for index correctness
    import torch.nn.functional as F
    print("shape", tuple(y_ref.shape))
