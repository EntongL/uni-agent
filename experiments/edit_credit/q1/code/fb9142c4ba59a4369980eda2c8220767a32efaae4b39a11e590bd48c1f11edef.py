import torch
import torch.nn as nn
import triton
import triton.language as tl


def _npo2(x):
    r = 1
    while r < x:
        r *= 2
    return r


@triton.jit
def _softmax_kernel(W, P,
                    N,
                    BN: tl.constexpr):
    row = tl.program_id(0)
    offs = row * N + tl.arange(0, BN)
    mrow = offs < N
    w = tl.load(W + offs, mask=mrow, other=float('-inf'))
    mx = tl.max(w, 0)
    e = tl.exp(w - mx)
    sm = tl.sum(e, 0)
    p = e / sm
    tl.store(P + offs, p, mask=mrow)


@triton.jit
def _multinomial_kernel(P, IDX,
                        N, S,
                        BS: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    pbase = P + row * N
    ibase = IDX + row * S
    offs_n = tl.arange(0, BN)
    pmask = offs_n < N
    p0 = tl.load(pbase + offs_n, mask=pmask, other=0.0)
    z = tl.zeros((BN,), tl.float32)
    f1 = tl.full((BN,), 1.0, tl.float32)
    cum0 = tl.cumsum(p0, 0)
    csum = tl.where(pmask, f1, z)
    csum = tl.cumsum(csum, 0)
    for s in tl.static_range(BS):
        seed = (row * BS + s) * 747796405 + 2891336453
        b = tl.randint(seed, 0, N, tl.float32)
        inb = tl.where(pmask, cum0 <= b, z)
        preb = tl.where(pmask, csum > b, z)
        sel = inb & preb
        cnt = tl.sum(sel, 0)
        cnt = tl.where(cnt == 0.0, 1.0, cnt)
        idx1 = tl.sum(tl.where(sel, offs_n.to(tl.float32), z), 0) / cnt
        omask = s < S
        tl.store(ibase + s, idx1, mask=omask)


@triton.jit
def _gemm_kernel(X, W, C,
                 M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    xptr = X + offs_m[:, None] * K + offs_k[None, :]
    wptr = W + offs_n[None, :] * K + offs_k[:, None]
    xmask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    wmask = (offs_n[None, :] < N) & (offs_k[:, None] < K)
    x = tl.load(xptr, mask=xmask, other=0.0)
    w = tl.load(wptr, mask=wmask, other=0.0)
    acc = tl.dot(x, w)
    cptr = C + offs_m[:, None] * N + offs_n[None, :]
    cmask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(cptr, acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        W = self.weight
        x = input_tensor
        N = W.shape[1]
        Nout = W.shape[0]
        M = x.shape[0]
        S = self.num_samples

        BN = _npo2(N)
        BS = _npo2(S)
        BM = 128
        BNt = 128
        BK = 128

        probs = torch.empty_like(W, device=W.device, dtype=torch.float32)
        idx = torch.empty((Nout, S), device=W.device, dtype=torch.int32)

        _softmax_kernel[(Nout,)](W, probs, N, BN=BN)
        _multinomial_kernel[(Nout,)](probs, idx, N, S, BS=BS, BN=BN)

        result = torch.empty((M, Nout), device=W.device, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(Nout, BNt), triton.cdiv(N, BK))
        _gemm_kernel[grid](x, W, result, M, Nout, N, BM=BM, BN=BNt, BK=BK)
        return result
