import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs1d(X, ACC, CNT, C0, T, OUT_T, S, LAM, BLK: tl.constexpr):
    c0 = tl.program_id(0)
    i = tl.arange(0, BLK)
    g = c0 * T + i
    m = i < T
    v = tl.load(X + g, mask=m, other=0.0)
    hh = tl.where(v < -LAM, v, tl.where(v < LAM, 0.0, v))
    t0 = tl.maximum(0, (OUT_T - 1) * S + 1 - T)
    j = i + t0
    macc = (j >= 0) & (j < OUT_T)
    jj = tl.where(macc, j, 0)
    tl.atomic_add(ACC + c0 * OUT_T + jj, hh, mask=macc)
    tl.atomic_add(CNT + c0 * OUT_T + jj, 1, mask=macc)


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
            M = M * d
        T = shp[-1]
        K = self.kernel_size
        S = self.stride
        OUT_T = (T - K) // S + 1
        BLK = triton.next_power_of_2(T)
        acc = torch.zeros((M, OUT_T), device=x.device, dtype=x.dtype)
        cnt = torch.zeros((M, OUT_T), device=x.device, dtype=torch.int32)
        for c0 in range(0, M, 64):
            nb = min(64, M - c0)
            _hs1d[(nb,)](x, acc, cnt, c0, T, OUT_T, S, self.lambd, BLK=BLK)
        out = acc / cnt.to(x.dtype)
        return out.view(*shp[:-1], OUT_T)


class Model(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink = nn.Hardshrink(lambd=hardshrink_lambda)
        self.avg_pool1d = nn.AvgPool1d(kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        x = self.hardshrink(x)
        x = self.avg_pool1d(x)
        return x
