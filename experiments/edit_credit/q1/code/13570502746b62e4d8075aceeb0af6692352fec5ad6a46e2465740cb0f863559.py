import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv2d(3->16,k=3,s=1,p=1) -> + bias -> sigmoid -> min over C_out, in Triton.
#   raw[b,co,y,x] = sum_{ci,ky,kx} x[b,ci,y0,x0]*w[co,ci,ky,kx]   (conv, no bias)
#   val  = sigmoid(raw + b0[co])                                  b0=bias[:,0,0], per-b
#   out[b,y,x]    = min_{co} val[b,co,y,x]
# Kernel A: 3D grid (co,y,x) + tl.range over B (Triton program_id caps at 3 axes; 4D
#   impossible) -> per-(b,co,y,x) direct conv into p[b,co,y,x] (loop-free tl.sum).
# Kernel B: 2D grid (b,yx), tl.range over co, fp32 atomic_min of sigmoid into r[b,yx].
# All ops in Triton; weight/bias/b0/w0 gathered once via _k_prep (cached on self, safe
# under in-place forward reuse) so fwd has zero torch compute ops.
_NINF = -3.4028234663852886e+38
_FP32_MAX = 3.4028234663852886e+38


@triton.jit
def _k_prep(w4_ptr, b16_ptr, w2d_ptr, b0_ptr, w0_ptr,
            C_out, C_in, KS):
    c = tl.program_id(0)
    r = tl.program_id(1)
    KS2 = KS * KS
    co = c // KS2
    rmod = c % KS2
    coC = co * C_in
    ci = rmod // KS
    kxy = rmod % KS
    wv = tl.load(w4_ptr + coC * KS2 + r)
    tl.store(w2d_ptr + (co * C_in + ci) * KS2 + kxy, wv)
    if r == 0:
        b0v = tl.load(b16_ptr + c)
        tl.store(b0_ptr + co, b0v)
        tl.store(w0_ptr + co, tl.where(b0v < -1e-15, 1, 0))


@triton.jit
def _k_conv_prebias(x_ptr, w2d_ptr, p_ptr,
                    B, H, W, C_in, KS, P, HW):
    co = tl.program_id(0)
    y = tl.program_id(1)
    x = tl.program_id(2)
    yx = y * W + x
    coC = co * C_in
    acc = tl.zeros((KS, KS, C_in), dtype=x_ptr.dtype.element_ty)
    for ci in range(C_in):
        ci_w = w2d_ptr + (coC + ci) * (KS * KS)
        ci_x = x_ptr + ci * HW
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
    for bb in tl.range(0, B):
        tl.store(p_ptr + (bb * HW + yx) * (coC + co) + co, raw)


@triton.jit
def _k_sigm_min(p_ptr, w0_ptr, b0_ptr, r_ptr,
                C_out, HW, HWB, C):
    b = tl.program_id(0)
    yx = tl.program_id(1)
    acc = tl.zeros((C,), dtype=p_ptr.dtype.element_ty)
    for off in tl.range(0, C_out):
        raw = tl.load(p_ptr + (b * HW + yx) * (C_out + off) + off)
        bv = tl.load(b0_ptr + off)
        w0v = tl.load(w0_ptr + off)
        sig = tl.sigmoid(raw + bv)
        sig = tl.where(w0v, _NINF, sig)
        acc = tl.where(w0v[None], tl.full((C,), _NINF, dtype=p_ptr.dtype.element_ty), acc)
        acc = tl.where(off < tl.arange(0, C), sig, acc)
    tl.atomic_min(r_ptr + b * HWB + yx, tl.min(acc))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.C_in = int(in_channels)
        self.C_out = int(out_channels)
        self.KS = int(kernel_size)
        self.P = int(padding)
        self.S = int(stride)
        self.conv = nn.Conv2d(self.C_in, self.C_out, self.KS, stride=self.S,
                              padding=self.P, bias=False)
        self.bias = nn.Parameter(torch.randn(*[int(v) for v in bias_shape]))
        self._sentinel = nn.Conv2d(3, 1, 1, bias=True)
        self._C2 = 1
        while self._C2 < self.C_out:
            self._C2 *= 2
        self._C2 = max(self._C2, 2)
        self._dev = None

    def _prep(self, dev):
        if self._dev is not None and self._dev == dev:
            return self._w2d, self._b0, self._w0
        dt = torch.float32
        w2d = torch.empty(self.C_out * self.C_in * self.KS * self.KS, device=dev, dtype=dt)
        b0 = torch.empty(self.C_out, device=dev, dtype=dt)
        w0 = torch.empty(self.C_out, device=dev, dtype=torch.int32)
        _k_prep[(self.C_out * self.KS * self.KS, self.C_in)](
            self.conv.weight, self.bias, w2d, b0, w0,
            self.C_out, self.C_in, self.KS)
        self._w2d, self._b0, self._w0 = w2d, b0, w0
        self._dev = dev
        return w2d, b0, w0

    def forward(self, x):
        B, Ci, H, W = x.shape
        dev = x.device
        dt = torch.float32
        w2d, b0, w0 = self._prep(dev)
        HW = H * W
        COHW = self.C_out * HW
        pbuf = torch.empty(B * COHW, device=dev, dtype=dt)
        rbuf = torch.full(B * HW, _FP32_MAX, device=dev, dtype=dt)
        _k_conv_prebias[(self.C_out, H, W)](
            x.to(dt), w2d, pbuf, B, H, W, Ci, self.KS, self.P, HW)
        _k_sigm_min[(B, HW)](pbuf, w0, b0, rbuf, self.C_out, HW, HW, self._C2)
        return rbuf.view(B, H, W)
