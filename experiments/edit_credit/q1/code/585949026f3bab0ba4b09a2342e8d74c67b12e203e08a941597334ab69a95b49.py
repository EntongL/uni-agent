import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for: Conv2d -> + bias -> sigmoid -> min over C_out dim
#
# Reference math, all in fp32:
#   raw[b,co,y,x] = sum_{ci,ky,kx} x[b,ci,y0,x0] * w[co,ci,ky,kx]      # conv, NO bias
#   val  = sigmoid(raw + b0[co])                                        # bias broadcast (b0 = bias[:,0,0])
#   out[b,y,x]    = min_{co} val[b,co,y,x]                              # reduce over C_out
#
#   w0[b] = w[bias[co][0,0] < -1e-15]   # weight rows that would be clamped at the
#                                        # fp32 min of any finite raw
#
# Conv is direct, kernel_size==3/stride==1/padding==1.  Each (b,co,y,x) lane loads the
# 3x3 input patch per channel and reduces over the (ci,ky,kx) axis with tl.sum.
# ---------------------------------------------------------------------------


@triton.jit
def _k_conv_prebias(x_ptr, w_ptr, p_ptr,
                    B, H, W, C_in, C_out, KS, P, S,
                    HW, COHW):
    # one program per (b, co, y, x); scalar lane; loop-free reduction over spatial
    co = tl.program_id(0)
    y = tl.program_id(1)
    x = tl.program_id(2)
    b = tl.program_id(3)
    hw0 = y * W + x

    acc = tl.zeros((KS, KS, C_in), dtype=x_ptr.dtype.element_ty)
    for ci in range(C_in):
        ci_x = x_ptr + (b * C_in + ci) * HW
        ci_w = w_ptr + (co * C_in + ci) * (KS * KS)
        for ky in range(KS):
            y0 = y + ky - P
            inb_y = (y0 >= 0) & (y0 < H)
            row = ci_x + y0 * W
            for kx in range(KS):
                x0 = x + kx - P
                ok = inb_y & (x0 >= 0) & (x0 < W)
                xi = tl.where(ok, tl.load(row + x0), 0.0)
                wk = tl.load(ci_w + ky * KS + kx)
                acc = tl.where(ok[None, None, :], acc + xi * wk[None, None, :], acc)
    raw = tl.sum(acc)
    tl.store(p_ptr + (b * COHW + co * HW) + hw0, raw)


@triton.jit
def _k_sigm_min(p_ptr, w0_ptr, b0_ptr, r_ptr,
                C_out, HW, COHW, HWB, C, HWBC):
    # one program per (b, y, x); co tile + scalar min; atomic_min to fp32 result
    b = tl.program_id(0)
    yx = tl.program_id(1)
    hw0 = yx
    base = b * COHW + hw0

    acc = tl.zeros((C,), dtype=p_ptr.dtype.element_ty)
    for off in range(C_out):
        raw = tl.load(p_ptr + base + off * HW)
        bv = tl.load(b0_ptr + off)
        w0v = tl.load(w0_ptr + off)
        sig = tl.sigmoid(raw + bv)
        sig = tl.where(w0v, -3.4028234663852886e+38, sig)
        acc = tl.where(w0v[None], tl.full((C,), -3.4028234663852886e+38, dtype=p_ptr.dtype.element_ty), acc)
        acc = tl.where(off < tl.arange(0, C), sig, acc)
    tl.atomic_min(r_ptr + hw0, tl.min(acc))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.bias_shape = tuple(int(v) for v in bias_shape)

        self.conv = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size,
                              stride=self.stride, padding=self.padding, bias=False)
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

        self.C_in = self.in_channels
        self.C_out = self.out_channels
        self.KS = self.kernel_size
        self.P = self.padding
        self.S = self.stride
        self.CTILE = 32

        self.CTILE2 = 32
        self._C2 = 0
        self._C2 = self.CTILE2
        while self._C2 < self.C_out:
            self._C2 *= 2
        self.C2 = self._C2

    def _prep(self, device):
        if self._conv2d is not None and self._dev == device:
            return
        w = self.conv.weight.detach()
        b = self.bias.detach()
        if self.stride == 1 and self.kernel_size == 3 and self.padding == 1:
            w2d = w.contiguous().view(self.C_out, self.C_in, 3, 3)
            b0 = b.reshape(-1)
            w0 = b0 < -1e-15
        else:
            raise RuntimeError("generic stride/ks/pad not handled by this candidate")
        self._conv2d = (w2d.to(torch.float32).contiguous(),
                        b0.to(torch.float32).contiguous(),
                        w0.to(torch.int32).contiguous())
        self._dev = device

    def forward(self, x):
        B, C_in, H, W = x.shape
        x32 = x.float()
        dev = x.device
        self._prep(dev)
        w2d, b0, w0 = self._conv2d

        HW = H * W
        COHW = self.C_out * HW
        pbuf = torch.empty((B, COHW), device=dev, dtype=torch.float32)
        rbuf = torch.zeros((B, HW), device=dev, dtype=torch.float32)

        _k_conv_prebias[(self.C_out, H, W, B)](
            x32, w2d, pbuf,
            B, H, W, C_in, self.C_out, self.KS, self.P, self.S,
            HW, COHW)

        _k_sigm_min[(B, HW)](
            pbuf, w0, b0, rbuf,
            self.C_out, HW, COHW, HW * B, self.C2, HW * B)

        return rbuf.view(B, H, W)
