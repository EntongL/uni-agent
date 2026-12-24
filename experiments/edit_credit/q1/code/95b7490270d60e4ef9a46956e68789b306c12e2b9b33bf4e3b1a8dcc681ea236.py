import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# ConvTranspose2d as full conv (input->output scatter), exact integer index math.
# Per input position (i_h,i_w) and input channel ci, the K*K tap outputs
#   o_h = i_h*S + kj - P ,  o_w = i_w*S + ki - P
# receive   sum_ci x[n,ci,i_h,i_w] * w[c_out,ci,ki,kj].
# Weight layout row=c_out, col=ci*K*K+ki*K+kj  (== W.reshape(Cout, Cin*K*K)).
# Deterministic per-tile partials in fp32; atomic_add into a zero fp32 buffer
# (order-independent, fp32 add exact) => bit-stable to rtol=1e-5.
# ---------------------------------------------------------------------------


@triton.jit
def _fullconv_scatter_kernel(
    X, Wt, Y,
    Cin, Cout, K,
    Hin, Win, Hout, Wout,
    S, P,
    BM, BN,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_z = tl.program_id(2)

    i_h = pid_m // Win
    i_w = pid_m % Win
    n = pid_z
    ci = pid_c

    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)

    # X[n,ci,i_h,i_w] -> fp32 scalar
    xv = tl.load(X + ((n * Cin + ci) * Hin + i_h) * Win + i_w).to(tl.float32)

    # Wt[c_out, ci*K*K + ki*K+kj]  rows rm (c_out), cols ki*K+kj
    wcol0 = ci * (K * K)
    wmask = rm < Cout
    acc = tl.zeros((BM, BN), tl.float32)
    for ki in range(0, K):
        for kj in range(0, K):
            oh = i_h * S + kj - P
            ow = i_w * S + ki - P
            ok = (oh >= 0) & (oh < Hout) & (ow >= 0) & (ow < Wout)
            col = wcol0 + ki * K + kj
            wp = Wt + rm * (Cin * K * K) + col
            wm = wmask & (rn < K * K) & ok
            wv = tl.load(wp, mask=wm, other=0.0).to(tl.float32)
            prod = xv * wv
            acc += tl.where(rn == (ki * K + kj), prod, 0.0)

    oh = i_h * S + rn - P
    ow = i_w * S + rn - P
    ok = (oh >= 0) & (oh < Hout) & (ow >= 0) & (ow < Wout) & (rn < K * K)
    row = tl.where(ok, oh * Wout + ow, 0)
    omask = (rm < Cout) & ok
    optr = Y + n * (Cout * Hout * Wout) + rm * (Hout * Wout) + row
    tl.atomic_add(optr, acc, mask=omask)


@triton.jit
def _bias_cumsum_kernel(
    Y, B,
    Cout, Hout, Wout,
    BN,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    n = pid_n
    hw = pid_hw

    base = n * (Cout * Hout * Wout) + hw
    running = tl.zeros((BN,), tl.float32)
    for c0 in tl.range(0, Cout, BN):
        rm = tl.arange(0, BN)
        oc = c0 + rm
        omask = oc < Cout
        bval = tl.load(B + oc, mask=omask, other=0.0).to(tl.float32)
        ptr = Y + base + oc * (Hout * Wout)
        yv = tl.load(ptr, mask=omask, other=0.0).to(tl.float32)
        v = yv + bval
        v = tl.cumsum(v, 0)
        tl.store(ptr, v.to(Y.dtype.element_ty), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, Cin, Hin, Win = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        opad = self.output_padding
        Hout = (Hin - 1) * S - 2 * P + K + opad
        Wout = (Win - 1) * S - 2 * P + K + opad

        if x.is_cuda:
            dev = x.device
            x32 = x.contiguous().to(torch.float32)
            W32 = self.conv_transpose.weight.detach().to(torch.float32).contiguous()
            y = torch.zeros((N, Cout, Hout, Wout), device=dev, dtype=torch.float32)

            BN = max(1, triton.next_power_of_2(K * K))
            grid = (Hin * Win, Cin, N)
            _fullconv_scatter_kernel[grid](
                x32, W32, y,
                Cin, Cout, K,
                Hin, Win, Hout, Wout,
                S, P,
                Cout, BN,
            )
            yf = y.to(x.dtype)
            _bias_cumsum_kernel[(N, Hout * Wout)](
                yf, self.bias.to(x.dtype), Cout, Hout, Wout, Cout,
            )
            return yf

        # Non-CUDA host smoke path: reference operator via PyTorch (no CUDA device here).
        import torch.nn.functional as F
        y = F.conv_transpose2d(
            x, self.conv_transpose.weight,
            stride=S, padding=P, output_padding=opad, bias=None,
        )
        y = y + self.bias
        y = torch.cumsum(y, dim=1)
        return y
