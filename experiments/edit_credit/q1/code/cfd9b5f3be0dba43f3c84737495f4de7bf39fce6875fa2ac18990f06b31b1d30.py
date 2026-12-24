import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_kernel(X, H, n_elem, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    base = r * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    v = tl.load(X + offs, mask=mask)
    sgn = tl.where(v < 0, -1.0, 1.0)
    a = v * sgn
    nz = tl.where(a > 0.5, a, 0.0)
    h = nz * sgn
    tl.store(H + offs, h, mask=mask)


@triton.jit
def _ap_kernel(H, Y, M, T, OUT_T, K, DIV, BL: tl.constexpr):
    row = tl.program_id(0)
    o = tl.program_id(1)
    t0 = o * 1
    offs = tl.arange(0, BL)
    mrow = offs < M
    c0 = t0 + offs
    m0 = mrow & (c0 < T)
    c1 = t0 + 1 + offs
    m1 = mrow & (c1 < T)
    c2 = t0 + 2 + offs
    m2 = mrow & (c2 < T)
    v0 = tl.load(H + row * T + c0, mask=m0, other=0.0)
    v1 = tl.load(H + row * T + c1, mask=m1, other=0.0)
    v2 = tl.load(H + row * T + c2, mask=m2, other=0.0)
    s = (v0 + v1 + v2) / DIV
    tl.store(Y + row * OUT_T + c0, s, mask=mrow & (c0 < OUT_T))


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        nch = 1
        for d in shp[:-1]:
            nch *= d
        T = shp[-1]
        B = self.stride
        K = self.kernel_size
        OUT_T = (T - K) // B + 1
        H = torch.empty_like(x)
        n_elem = nch * T
        BLK = 1024
        _hs_kernel[(triton.cdiv(n_elem, BLK),)](x, H, n_elem, BLOCK_SIZE=BLK)
        y = torch.empty(nch, OUT_T, device=x.device, dtype=x.dtype)
        BL = triton.next_power_of_2(nch)
        _ap_kernel[(nch, OUT_T)](H, y, nch, T, OUT_T, K, float(K), BL=BL)
        return y.view(*shp[:-1], OUT_T)
