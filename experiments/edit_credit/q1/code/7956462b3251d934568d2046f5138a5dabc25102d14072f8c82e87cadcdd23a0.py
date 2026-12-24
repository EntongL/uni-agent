import torch
import torch.nn as nn
import triton
import triton.language as tl

_NEG_INF = tl.constexpr(float("-inf"))


@triton.jit
def _rank_topk_kernel(XP, RB, K, N, RANKS, OP, NB, KMAX, BM: tl.constexpr):
    b = tl.load(OP)
    g = b.to(tl.int64) * N
    xbase = XP + g
    rb = RB + g
    cnt = tl.zeros((BM,), tl.int32)
    for i in range(0, N, BM):
        j = i + tl.arange(0, BM)
        msk = j < N
        xi = tl.load(xbase + j, mask=msk, other=_NEG_INF)
        bit = xi.to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
        for t in range(0, NB):
            tv = tl.load(RANKS + b * KMAX + t, mask=(t < K), other=_NEG_INF)
            tbit = tv.to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            cnt += ((tbit > bit) | ((tbit == bit) & (j < i))).to(tl.int32)
        tl.store(rb + j, cnt.to(tl.float32, bitcast=True).to(tl.int32, bitcast=True), mask=msk)
    rmask = tl.arange(0, BM) < N
    for i in range(0, N, BM):
        j = i + tl.arange(0, BM)
        r = tl.load(rb + j, mask=rmask, other=2147483647).to(tl.int32)
        cnt = tl.where(j < N, r, cnt)
    tl.store(RANKS + b * KMAX + tl.arange(0, BM), cnt.to(tl.float32, bitcast=True), mask=tl.arange(0, BM) < K)


@triton.jit
def _elu_gather_kernel(XP, YP, RB, RANKS, K, N, NB, KMAX, BM: tl.constexpr):
    b = tl.program_id(0)
    g = b.to(tl.int64) * N
    xbase = XP + g
    rb = RB + g
    acc = tl.zeros((BM,), tl.float32)
    for i in range(0, N, BM):
        j = i + tl.arange(0, BM)
        msk = j < N
        r = tl.load(rb + j, mask=msk, other=2147483647).to(tl.int32)
        sel = r < K
        acc += tl.where(sel, tl.load(xbase + j, mask=msk & sel, other=0.0), 0.0)
        for t in range(0, NB):
            rbit = r.to(tl.int32).to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            tbit = tl.load(RANKS + b * KMAX + t, mask=(t < K), other=_NEG_INF).to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            tl.store(YP + b * KMAX + t, (rbit == tbit).to(tl.float32), mask=(t < K))
    xg = tl.sum(acc, 0).to(tl.float32)
    xneg = tl.where(xg < 0.0, xg, -0.0)
    eneg = tl.exp(xneg - 1.0) + 1.0
    y = tl.where(xg < 0.0, eneg, xg)
    tl.store(YP + b * KMAX + tl.arange(0, BM), y, mask=tl.arange(0, BM) < K)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        x32 = x.view(torch.float32)
        xflat = x32.reshape(-1, x32.shape[-1])
        B, N = xflat.shape
        k = min(self.k, N)
        KMAX = self.k if self.k > 0 else 1
        NB = triton.cdiv(KMAX, 128)
        BM = min(128, max(16, triton.next_power_of_2(N)))
        BK = min(128, max(16, triton.next_power_of_2(KMAX)))

        rb = torch.empty((B * N,), dtype=torch.int32, device=x.device)
        ranks = torch.empty((B, KMAX), dtype=torch.float32, device=x.device)
        yp = torch.empty((B, KMAX), dtype=torch.float32, device=x.device)

        _rank_topk_kernel[(B,)](
            xflat, rb, k, N, ranks, yp, NB, KMAX, BM=BM
        )
        _elu_gather_kernel[(B,)](
            xflat, yp, rb, ranks, k, N, NB, KMAX, BM=BK
        )

        return yp[:, :k].view(*x.shape[:-1], k)
