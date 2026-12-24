import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_1d_kernel(X, Out, N, CORR):
    offs = tl.arange(0, N)
    v = tl.load(X + offs)
    mean = tl.sum(v) / N
    d = v - mean
    var = tl.sum(d * d) / N
    var = var * CORR
    var = tl.maximum(var, 0.0)
    tl.store(Out, tl.sin(tl.sqrt(var)))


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
    var = (tl.sum(acc2) / N) * CORR
    var = tl.maximum(var, 0.0)
    tl.store(Out + r, tl.sin(tl.sqrt(var)))


@triton.jit
def _std_sin_2d_kernel(X, Out, R, N, C, BLOCK_R, BLOCK_C, CORR):
    rm = tl.arange(0, BLOCK_R)
    rc = tl.arange(0, BLOCK_C)
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_C
    rr = r0 + rm
    cc = c0 + rc
    rmask = rr[:, None] < R
    cmask = cc[None, :] < C
    mrow = X + rr[:, None] * N * C
    acc1 = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for i in tl.range(0, N):
        acc1 += tl.load(mrow + i * C + cc[None, :],
                        mask=rmask & cmask, other=0.0)
    mean = tl.sum(acc1, 1) / N
    acc2 = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for i in tl.range(0, N):
        v = tl.load(mrow + i * C + cc[None, :],
                    mask=rmask & cmask, other=0.0)
        d = v - mean[:, None]
        acc2 += d * d
    var = (tl.sum(acc2, 1) / N) * CORR
    var = tl.maximum(var, 0.0)
    tl.store(Out + rr, tl.sin(tl.sqrt(var)), mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        D = x.dim()
        dev = x.device
        outshape = tuple(s for i, s in enumerate(x.shape) if i != self.dim)
        R = x.numel() // x.shape[self.dim]
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        N = x.shape[self.dim]
        corr = (float(N) / float(N - 1)) if N > 1 else 1.0

        if D == 1:
            if N > 0:
                _std_sin_1d_kernel[(1,)](x.view(-1), out, N, corr)
            return out.view(torch.Size(outshape))

        if self.dim == 0:
            C = 1
            if R > 0 and N > 0:
                _std_sin_row_kernel[(R,)](x.view(R, N, 1), out, C, N, 1, corr)
            return out.view(torch.Size(outshape))

        if self.dim == D - 1:
            C = x.shape[D - 1]
            if R > 0 and N > 0 and C > 0:
                _std_sin_row_kernel[(R,)](x.view(R, N, C), out, C, N,
                                          max(triton.next_power_of_2(C), 1), corr)
            return out.view(torch.Size(outshape))

        # generic non-last-dim fast path: R' x N x C2 with C2 = prod(dim+1..D-1)
        s = list(x.shape)
        Ns = s[self.dim]
        C2 = 1
        for k in range(self.dim + 1, D - 1):
            C2 *= s[k]
        R2 = 1
        for k in range(0, self.dim):
            R2 *= s[k]
        x2 = x.view(R2, Ns, C2)
        if C2 == 1:
            _std_sin_row_kernel[(R,)](x2, out, 1, Ns, 1, corr)
        else:
            _std_sin_2d_kernel[(triton.cdiv(R2, 16), triton.cdiv(C2, 64))](
                x2, out, R2, Ns, C2, 16, 64, corr)
        return out.view(torch.Size(outshape))
