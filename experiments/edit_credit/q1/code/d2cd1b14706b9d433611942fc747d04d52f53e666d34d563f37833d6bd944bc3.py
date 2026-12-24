import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k1(X, Y, N, M, NB: tl.constexpr):
    pid = tl.program_id(0)
    c = pid * NB + tl.arange(0, NB)
    r = tl.arange(0, M)
    m = (r[:, None] < M) & (c[None, :] < N)
    Xr = X + r[:, None] * M + c[None, :]
    x = tl.load(Xr, mask=m, other=0.0)
    x = tl.where(m, x, 0.0)
    s1 = tl.sum(x, 0)
    s2 = tl.sum(x * x, 0)
    mn = s1 / M
    vv = (s2 - M * mn * mn) / (M - 1.0)
    vvv = tl.where(vv < 0.0, 0.0, vv)
    yy = tl.sin(tl.sqrt(vvv))
    tl.store(Y + c, yy, mask=c < N)


@triton.jit
def _k2(X, Y, N, M, NB: tl.constexpr):
    pid = tl.program_id(0)
    c = pid * NB + tl.arange(0, NB)
    r = tl.arange(0, M)
    m = (r[:, None] < M) & (c[None, :] < N)
    Xr = X + r[:, None] * M + c[None, :]
    x = tl.load(Xr, mask=m, other=0.0)
    x = tl.where(m, x, 0.0)
    s1 = tl.sum(x, 0)
    s2 = tl.sum(x * x, 0)
    mn = s1 / M
    vv = (s2 - M * mn * mn) / (M - 1.0)
    vvv = tl.where(vv < 0.0, 0.0, vv)
    yy = tl.sin(tl.sqrt(vvv))
    tl.store(Y + c, yy, mask=c < N)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        od = x.dim()
        d = (self.dim + od) % od
        if d == 0:
            A = x
            R = int(x.shape[0])
            N = int(x.numel() // R)
            out_shape = shp[1:]
        elif d == od - 1:
            A = x
            R = int(x.shape[-1])
            N = int(x.numel() // R)
            out_shape = shp[:-1]
        else:
            pre = 1
            for j in range(d):
                pre *= int(x.shape[j])
            post = 1
            for j in range(d + 1, od):
                post *= int(x.shape[j])
            R = int(x.shape[d])
            A = x.reshape(pre, R, post).permute(1, 0, 2).contiguous().reshape(R, pre * post)
            N = int(x.numel() // R)
            out_shape = [int(x.shape[j]) for j in range(od) if j != d]
        R = int(A.shape[0])
        N = int(A.shape[1])
        if x.is_cuda:
            dev = x.device
        else:
            dev = torch.device('npu:0')
        y = torch.empty((N,), device=dev, dtype=x.dtype)
        nb = 64
        if nb > N:
            nb = 1
        while (nb < N) and (N % nb != 0):
            nb = nb // 2
        if nb <= 1:
            nb = 1
        grid = (N // nb,)
        _k1[grid](A, y, N, R, NB=nb)
        if nb > 1:
            _k2[grid](A, y, N, R, NB=nb)
        out = y.reshape(out_shape)
        return out
