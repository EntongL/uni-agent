import torch
import torch.nn as nn
import triton
import triton.language as tl

_NEG_INF = tl.constexpr(float("-inf"))


@triton.jit
def _rank_topk_kernel(XP, RB, TIDX, KMAX, N, K, BM: tl.constexpr):
    kmaxs = tl.load(TIDX + KMAX - 1).to(tl.int32)
    Ns = tl.load(TIDX + N - 1).to(tl.int32)
    Ks = tl.load(TIDX + K - 1).to(tl.int32)
    b = tl.load(TIDX)
    xbase = XP + b.to(tl.int64) * Ns
    rb = RB + b.to(tl.int64) * Ns
    cnt = tl.zeros((BM,), tl.int32)
    for i in range(0, Ns, BM):
        j = i + tl.arange(0, BM)
        msk = j < Ns
        xi = tl.load(xbase + j, mask=msk, other=_NEG_INF)
        bit = xi.to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
        for t in range(0, kmaxs):
            tv = tl.load(RB + t, mask=(t < Ks), other=_NEG_INF)
            tbit = tv.to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            cnt += ((tbit > bit) | ((tbit == bit) & (j < i))).to(tl.int32)
        tl.store(rb + j, cnt.to(tl.float32, bitcast=True).to(tl.int32, bitcast=True), mask=msk)
    cnt2 = tl.load(rb + tl.arange(0, BM), mask=tl.arange(0, BM) < Ns, other=2147483647).to(tl.int32)
    tl.store(RB + tl.arange(0, BM), cnt2.to(tl.float32, bitcast=True), mask=tl.arange(0, BM) < kmaxs)


@triton.jit
def _elu_gather_kernel(XP, RB, TIDX, KMAX, N, K, BM: tl.constexpr):
    b = tl.program_id(0)
    kmaxs = tl.load(TIDX + KMAX - 1).to(tl.int32)
    Ns = tl.load(TIDX + N - 1).to(tl.int32)
    Ks = tl.load(TIDX + K - 1).to(tl.int32)
    rb = RB + b.to(tl.int64) * Ns
    xbase = XP + b.to(tl.int64) * Ns
    cnt = tl.zeros((BM,), tl.float32)
    for i in range(0, Ns, BM):
        j = i + tl.arange(0, BM)
        msk = j < Ns
        r = tl.load(rb + j, mask=msk, other=2147483647).to(tl.int32)
        sel = r < Ks
        cnt += tl.where(sel, tl.load(xbase + j, mask=msk & sel, other=0.0), 0.0)
        for t in range(0, kmaxs):
            rbit = r.to(tl.int32).to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            tbit = tl.load(rb + t, mask=(t < Ks), other=_NEG_INF).to(tl.float32, bitcast=True).to(tl.uint32, bitcast=True)
            tl.store(rb + t, (rbit == tbit).to(tl.float32), mask=(t < Ks))
    xg = tl.sum(cnt, 0).to(tl.float32)
    xneg = tl.where(xg < 0.0, xg, -0.0)
    eneg = tl.exp(xneg - 1.0) + 1.0
    y = tl.where(xg < 0.0, eneg, xg)
    tl.store(rb + tl.arange(0, BM), y, mask=tl.arange(0, BM) < kmaxs)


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
        BK = min(128, max(16, triton.next_power_of_2(KMAX)))
        BM = min(128, max(16, triton.next_power_of_2(N)))

        tidx = torch.tensor([0, 0, KMAX, N, k], dtype=torch.int32, device=x.device)
        rp = torch.empty((B * KMAX,), dtype=torch.float32, device=x.device)
        rb = torch.empty((B * N,), dtype=torch.float32, device=x.device)

        _rank_topk_kernel[(B,)](xflat, rp, tidx, KMAX, N, k, BM=BK)
        _elu_gather_kernel[(B,)](xflat, rb, tidx, KMAX, N, k, BM=BK)

        return rb[:, :k].view(*x.shape[:-1], k)
