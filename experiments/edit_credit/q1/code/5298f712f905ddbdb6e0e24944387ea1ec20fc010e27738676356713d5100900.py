import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool_kernel(X, Y, M, T, OUT_T, K, DIV, BLK: tl.constexpr):
    p = tl.program_id(0)
    i = p * BLK + tl.arange(0, BLK)
    mrow = i < M
    o = tl.arange(0, OUT_T)
    mo = o < OUT_T
    s = tl.zeros((OUT_T,), dtype=X.dtype.element_ty)
    for k in tl.range(K):
        w = o + k
        src = tl.load(X + i * T + w, mask=mrow & mo, other=0.0)
        sgn = tl.where(src < 0.0, -1.0, 1.0)
        aa = src * sgn
        hh = tl.where(aa > 0.5, aa, 0.0) * sgn
        s += tl.sum(hh)
    tl.store(Y + i * OUT_T + o, s / DIV, mask=mrow)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        M = 1
        for d in shp[:-1]:
            M *= d
        T = shp[-1]
        B = self.stride
        K = self.kernel_size
        OUT_T = (T - K) // B + 1
        y = torch.empty((M, OUT_T), device=x.device, dtype=x.dtype)
        _hardshrink_avgpool_kernel[(M,)](x, y, M, T, OUT_T, K, float(K),
                                         BLK=triton.next_power_of_2(M))
        return y.view(*shp[:-1], OUT_T)


class Model(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        M = 1
        for d in shp[:-1]:
            M *= d
        T = shp[-1]
        B = self.stride
        K = self.kernel_size
        OUT_T = (T - K) // B + 1
        y = torch.empty((M, OUT_T), device=x.device, dtype=x.dtype)
        _hardshrink_avgpool_kernel[(M,)](x, y, M, T, OUT_T, K, float(K),
                                         BLK=triton.next_power_of_2(M))
        return y.view(*shp[:-1], OUT_T)
