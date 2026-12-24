import torch
import triton
import triton.language as tl


@triton.jit
def _cos_kernel(X, COS, total, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    m = offs < total
    tl.store(COS + offs, tl.cos(tl.load(X + offs, mask=m, other=0.0)), mask=m)


@triton.jit
def _scan_kernel(X, OUT, M, N, BS):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < N
    v = tl.load(X + offs, mask=m, other=0.0)
    s = tl.sum(v, 0)
    r = tl.arange(0, BS) < (pid * BS)
    tl.store(OUT + offs, tl.where(r, s, 0.0), mask=m)


@triton.jit
def _scan_kernel_1(X, OUT, N):
    offs = tl.arange(0, 1)
    m = offs < N
    tl.store(OUT + offs, tl.load(X + offs, mask=m, other=0.0), mask=m)


@triton.jit
def _add_kernel(A, B, OUT, total, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BM + tl.arange(0, BM)
    m = offs < total
    a = tl.load(A + offs, mask=m, other=0.0)
    b = tl.load(B + offs, mask=m, other=0.0)
    tl.store(OUT + offs, a + b, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        total = M * N
        xf = x.view(total)
        cosx = torch.empty_like(xf)
        S = torch.empty_like(xf)
        C = torch.empty_like(xf)
        O = torch.empty_like(xf)
        _cos_kernel[(triton.cdiv(total, 256),)](xf, cosx, total, BM=256)
        if M == 1:
            _scan_kernel_1[(1,)](xf, S, N)
        else:
            _scan_kernel[(triton.cdiv(N, 1024),)](xf, S, M, N, BS=1024)
        _add_kernel[(triton.cdiv(total, 256),)](S, cosx, C, total, BM=256)
        if N == 1:
            _scan_kernel_1[(1,)](C, O, M)
        else:
            _scan_kernel[(triton.cdiv(M, 1024),)](C, O, N, M, BS=1024)
        return O.view(M, N)
