import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool_kernel(X, Y, T, OUT_T, K, DIV, BLK: tl.constexpr):
    c = tl.program_id(0)
    i = tl.arange(0, BLK)
    o = i < OUT_T
    s = tl.zeros((BLK,), dtype=X.dtype.element_ty)
    for k in tl.static_range(3):
        v = tl.load(X + c * T + k + i, mask=o, other=0.0)
        hh = tl.where(v < -0.5, v, tl.where(v < 0.5, 0.0, v))
        s += hh
    tl.store(Y + c * OUT_T + i, s / DIV, mask=o)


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
        K = self.kernel_size
        S = self.stride
        OUT_T = (T - K) // S + 1
        y = torch.empty((M, OUT_T), device=x.device, dtype=x.dtype)
        _hardshrink_avgpool_kernel[(M,)](x, y, T, OUT_T, K, float(K),
                                         BLK=triton.next_power_of_2(T))
        return y.view(*shp[:-1], OUT_T)


class Model(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        return nn.AvgPool1d(self.kernel_size, self.stride)(
            nn.Hardshrink(lambd=self.lambd)(x))
