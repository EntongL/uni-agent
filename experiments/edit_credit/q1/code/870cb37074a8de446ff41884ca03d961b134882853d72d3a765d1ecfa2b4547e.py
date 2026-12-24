import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConvTranspose2d implemented as a transposed-convolution gather in Triton.
# out[n,oc,oh,ow] = sum_{cin,ki,kj} x[n,cin,ih,iw] * wt[oc,cin,ki,kj]
# with ih = (oh + P - kj) // S, iw = (ow + P - ki) // S  (S*K even -> exact).
# All loop bounds / arange extents are tl.constexpr (Python int literals),
# which is required by Triton 3.2.x for tl.arange / tl.static_range.


@triton.jit
def _ct_kernel(
    x, w, out,
    N: tl.constexpr,
    Cin: tl.constexpr, Cout: tl.constexpr, K: tl.constexpr,
    Hin: tl.constexpr, Win: tl.constexpr, Hout: tl.constexpr, Wout: tl.constexpr,
    S: tl.constexpr, P: tl.constexpr,
):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    acc = 0.0
    for cin in tl.static_range(Cin):
        for ki in tl.static_range(K):
            for kj in tl.static_range(K):
                ih = (oh + P - kj) // S
                iw = (ow + P - ki) // S
                inb = (ih >= 0) & (ih < Hin) & (iw >= 0) & (iw < Win)
                ihc = tl.where(inb, ih, 0)
                iwc = tl.where(inb, iw, 0)
                xv = tl.load(x + ((n * Cin + cin) * Hin + ihc) * Win + iwc).to(tl.float32)
                wv = tl.load(w + ((oc * Cin + cin) * K + ki) * K + kj).to(tl.float32)
                acc += tl.where(inb, wv * xv, 0.0)
    tl.store(out + ((n * Cout + oc) * Hout + oh) * Wout + ow, acc.to(out.dtype.element_ty))


@triton.jit
def _bc_kernel(
    y, b,
    Cout: tl.constexpr, Hout: tl.constexpr, Wout: tl.constexpr,
    BN: tl.constexpr,
):
    hw = tl.program_id(0)
    n = tl.program_id(1)
    rC = tl.arange(0, BN)
    omask = rC < Cout
    base = y + n * (Cout * Hout * Wout) + hw
    ptr = base + rC * (Hout * Wout)
    bv = tl.load(b + rC, mask=omask, other=0.0).to(tl.float32)
    yv = tl.load(ptr, mask=omask, other=0.0).to(tl.float32)
    v = tl.cumsum(yv + bv, 0)
    tl.store(ptr, v.to(y.dtype.element_ty), mask=omask)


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

        dev = x.device
        dt = x.dtype
        x32 = x.contiguous().float()
        wt = self.conv_transpose.weight.detach().reshape(Cout, Cin, K, K).contiguous().float()

        y32 = torch.empty((N, Cout, Hout, Wout), device=dev, dtype=torch.float32)
        _ct_kernel[(N, Cout, Hout, Wout)](
            x32, wt, y32,
            N=N, Cin=Cin, Cout=Cout, K=K,
            Hin=Hin, Win=Win, Hout=Hout, Wout=Wout,
            S=S, P=P,
        )

        y = y32.to(dt).contiguous()
        bias = self.bias.detach().reshape(Cout).to(dt)
        _bc_kernel[(Hout * Wout, N)](
            y, bias,
            Cout=Cout, Hout=Hout, Wout=Wout, BN=Cout,
        )
        return y
