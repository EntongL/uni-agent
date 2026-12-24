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
                    N, Nout,
                    BN: tl.constexpr):
    row = tl.program_id(0)
    offs = row * N + tl.arange(0, BN)
    mrow = offs < Nout
    w = tl.load(W + offs, mask=mrow, other=float('-inf'))
    mx = tl.max(w, 0)
    e = tl.exp(w - mx)
    sm = tl.sum(e, 0)
    p = e / sm
    tl.store(P + offs, p, mask=mrow)


@triton.jit
def _multinomial_kernel(P, IDX,
                        N, S, Nout,
                        BS: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    offs_s = tl.arange(0, BS)
    pmask = offs_n < Nout
    p0 = tl.load(P + row * N + offs_n, mask=pmask, other=0.0)
    z = tl.zeros((BN,), tl.float32)
    cum0 = tl.cumsum(p0, 0)
    csum = tl.where(pmask, p0 > 0.0, z)
    csum = tl.cumsum(csum, 0)
    rbase = (row * 2654435761 + 40503) & 2147483647
    rs = (rbase + offs_s * 2246822519) & 2147483647
    u = rs.to(tl.float32) * (1.0 / 2147483648.0)
    uu = tl.broadcast_to(u[:, None], (BS, BN))
    preb = tl.broadcast_to(csum > 0.0, (BS, BN))
    inb = uu <= cum0[None, :]
    sel = (inb & preb) | ((cum0 == uu) & preb)
    cnt = tl.sum(sel.to(tl.float32), 1)
    cnt = tl.where(cnt == 0.0, 1.0, cnt)
    idxv = tl.sum(tl.where(sel, offs_n[None, :].to(tl.float32), z[None, :]), 1) / cnt
    idxv = tl.where(idxv == 0.0, 0.0, idxv)
    omask = offs_s < S
    tl.store(IDX + row * S + offs_s, idxv.to(tl.int32), mask=omask)


@triton.jit
def _gemm_kernel(X, Wt, C,
                 M, Nout, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    xptr = X + offs_m[:, None] * K + offs_k[None, :]
    wptr = Wt + offs_n[None, :] * K + offs_k[:, None]
    xmask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    wmask = (offs_n[None, :] < Nout) & (offs_k[:, None] < K)
    x = tl.load(xptr, mask=xmask, other=0.0)
    w = tl.load(wptr, mask=wmask, other=0.0)
    acc = tl.dot(x, w)
    cptr = C + offs_m[:, None] * Nout + offs_n[None, :]
    cmask = (offs_m[:, None] < M) & (offs_n[None, :] < Nout)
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

        BN = _npo2(Nout)
        BS = _npo2(S)
        BM = 128
        BNt = 128
        BK = 128

        probs = torch.empty((Nout, N), device=W.device, dtype=torch.float32)
        idx = torch.empty((Nout, S), device=W.device, dtype=torch.int32)

        _softmax_kernel[(Nout,)](W, probs, N, Nout, BN=BN)
        _multinomial_kernel[(Nout,)](probs, idx, N, S, Nout, BS=BS, BN=BN)

        result = torch.empty((M, Nout), device=W.device, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(Nout, BNt), triton.cdiv(N, BK))
        _gemm_kernel[grid](x, W, result, M, Nout, N, BM=BM, BN=BNt, BK=BK)
        return result
