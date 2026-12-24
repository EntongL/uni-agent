import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k(X, Y, N, M, n0, i0, i1):
    s1 = 0.0
    s2 = 0.0
    for i in range(i0, i1):
        x = tl.load(X + i * M + n0)
        s1 += x
        s2 += x * x
    mn = s1 / M
    vv = (s2 - M * mn * mn) / (M - 1.0)
    yy = tl.sin(tl.sqrt(vv))
    tl.store(Y + n0, yy)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        od = x.dim()
        d = (self.dim + od) % od
        if d == 0:
            A = x.contiguous()
            R = int(x.shape[0])
            out_shape = list(x.shape[1:])
        elif d == od - 1:
            A = x.contiguous()
            R = int(x.shape[-1])
            out_shape = list(x.shape[:-1])
        else:
            pre = 1
            post = 1
            for j in range(d):
                pre = pre * int(x.shape[j])
            for j in range(d + 1, od):
                post = post * int(x.shape[j])
            R = int(x.shape[d])
            A = x.reshape(pre, R, post).permute(1, 0, 2).contiguous().reshape(R, pre * post)
            out_shape = [int(x.shape[j]) for j in range(od) if j != d]
        R = int(A.shape[0])
        N = int(A.shape[1])
        A = A.contiguous()
        if x.dtype != torch.float16:
            A = A.to(torch.float16)
        y = torch.empty((N,), device=x.device, dtype=torch.float16)
        _k[(N,)](A, y, N, R, 0, 0, R)
        return y.reshape(out_shape)
