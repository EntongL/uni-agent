import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_row_kernel(X, Out, C, N, BLOCK_N, CORR):
    r = tl.program_id(0)
    base = X + r * N * C
    offs = tl.arange(0, BLOCK_N)

    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in tl.range(0, N):
        acc1 += tl.load(base + i * C + offs)
    mean = tl.sum(acc1) / N

    acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for i in tl.range(0, N):
        v = tl.load(base + i * C + offs)
        d = v - mean
        acc2 += d * d
    var = tl.sum(acc2) / N
    var = var * CORR
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    r_out = tl.sin(std)
    tl.store(Out + r, r_out)


@triton.jit
def _std_sin_1d_kernel(X, Out, N, CORR):
    offs = tl.arange(0, N)
    v = tl.load(X + offs)
    mean = tl.sum(v) / N
    d = v - mean
    var = tl.sum(d * d) / N
    var = var * CORR
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(Out, tl.sin(std))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        D = x.dim()
        numel = x.numel()
        dev = x.device
        outshape = tuple(s for i, s in enumerate(x.shape) if i != self.dim)

        if D == 1:
            N = x.numel()
            out = torch.empty((1,), dtype=torch.float32, device=dev)
            corr = (float(N) / float(N - 1)) if N > 1 else 1.0
            if N > 0:
                _std_sin_1d_kernel[(1,)](x.view(-1), out, N, corr)
            return out.view(torch.Size(outshape))

        if self.dim == 0:
            N = x.shape[0]
            C = 1
            R = x.numel() // N
            xflat = x.view(R, N, 1)
        else:
            N = x.shape[self.dim]
            C = 1
            for k in range(self.dim + 1, D):
                C *= x.shape[k]
            R = x.numel() // (N * C)
            xflat = x.view(R, N, C)

        out = torch.empty((R,), dtype=torch.float32, device=dev)
        if R > 0 and N > 0 and C > 0:
            corr = (float(N) / float(N - 1)) if N > 1 else 1.0
            BN = max(triton.next_power_of_2(C), 1)
            _std_sin_row_kernel[(R,)](xflat, out, C, N, BN, corr)
        return out.view(torch.Size(outshape))
