import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_general_kernel(
    x_ptr, s_ptr, out_ptr,
    B, NF, M, N,
    BN: tl.constexpr, BM: tl.constexpr,
):
    # program_id(0) -> flat position in [0, B*M*N); decode i=pos%N, b=pos//N
    # out[b,i] = (1/(NF*M)) * sum_{nf,m} x[b,nf,m,i]; out[b,i] = that * s
    pos = tl.program_id(0).to(tl.int64)
    i = pos % N
    b = pos // N
    nf0 = tl.arange(0, BN)
    m0 = tl.arange(0, BM)
    mmask = (m0 < M)[:, None]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for nf in tl.range(NF):
        off = ((b * NF + nf) * M + m0[:, None]) * N + i
        xk = tl.load(x_ptr + off, mask=mmask, other=0.0).to(tl.float32)
        acc += xk
    acc = tl.sum(acc, 1) + tl.sum(acc, 0)
    s = tl.load(s_ptr).to(tl.float32)
    res = (acc / (NF * M)) * s
    tl.store(out_ptr + pos, res)


@triton.jit
def _mean_2d_kernel(
    x_ptr, s_ptr, out_ptr,
    B, NF, M, N,
    BLOCK: tl.constexpr,
):
    # M == N power-of-two, contiguous last-dim slice; full 2D load, no partial rows.
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    b = pid_m // M
    i = pid_m % M
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    base = b * NF * M * N + i * N
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for nf in tl.range(NF):
        off2 = (base + nf * M * N) + offs_m[:, None] * N + offs_n[None, :]
        xk = tl.load(x_ptr + off2).to(tl.float32)
        acc += xk
    mean = tl.sum(acc) / (NF * M)
    s = tl.load(s_ptr).to(tl.float32)
    res = (mean * s).to(out_ptr.dtype.element_ty)
    outoff = (b * M + i) * N + offs_n
    tl.store(out_ptr + outoff, res)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _is_contig_2d(t, r, c):
    st = t.stride()
    nd = t.dim()
    if r < 0 or r >= nd:
        return False
    if t.is_contiguous():
        return True
    if c != nd - 1 or st[c] != 1:
        return False
    if any(st[k] != t.size(k + 1) * st[k + 1] for k in range(c - 1, -1, -1)):
        return False
    return st[r] == c * t.size(r + 1) * st[c + 1]


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.scalar_tensor = torch.scalar_tensor(1.0)
        self.num_features = num_features

    def forward(self, x):
        B, NF, M, N = x.shape
        out = torch.empty((B, 1, M, N), device=x.device, dtype=x.dtype)
        sc = self.scalar_tensor
        if sc.device != x.device:
            sc = sc.to(x.device)
        if sc.dtype != torch.float32:
            sc = sc.to(torch.float32)
        if not sc.is_contiguous():
            sc = sc.contiguous()

        if _is_pow2(M) and _is_pow2(N) and _is_contig_2d(x, 1, 3):
            xs = x.view(B, NF, M * N)
            if xs.stride(2) == 1:
                BLOCK = min(max(_next_pow2(M), 1), 1024)
                BMb = min(max(M // BLOCK, 1), 1024)
                BNb = min(max(N // BLOCK, 1), 1024)
                _mean_2d_kernel[(BMb, BNb)](
                    xs, sc, out, B, NF, M, N, BLOCK=BLOCK)
                return out

        if not x.is_contiguous():
            x = x.contiguous()
        BN = min(max(_next_pow2(NF), 1), 128)
        BM = min(max(_next_pow2(M), 1), 1024)
        _mean_general_kernel[(B * M * N,)](
            x, sc, out, B, NF, M, N, BN=BN, BM=BM)
        return out
