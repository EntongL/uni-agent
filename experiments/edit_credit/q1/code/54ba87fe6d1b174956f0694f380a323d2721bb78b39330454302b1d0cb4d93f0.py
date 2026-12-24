import torch
import torch.nn as nn
import triton
import triton.language as tl

_FI = tl.constexpr(float("-inf"))
_F1 = tl.constexpr(float(1.0))
_F0 = tl.constexpr(float(0.0))


@triton.jit
def _topk_elu_kernel(XP, YP, K, N, NB, Ksum, BK: tl.constexpr):
    b = tl.program_id(0)
    xbase = XP + b * N
    ybase = YP + b * N
    # pass A: value -> descending top-k slot pos(v) = cnt_gt(v)+1 + cnt_ge(v)-Ksum ; value-preserving.
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        tv = tl.load(xbase + j, mask=msk, other=_FI).to(tl.float32)
        cntgt = tl.zeros((BK,), tl.int32)
        for t in range(0, NB):
            tval = tl.load(xbase + t, mask=(t < K), other=_FI).to(tl.float32)
            cntgt += (tl.where(tval > tv, _F1, _F0) + tl.where((tval == tv) & (t < j), _F1, _F0)).to(tl.int32)
        cntge = cntgt + (tl.where(tval == tv, _F1, _F0) + tl.where((tval == tv) & (t < j), _F1, _F0)).to(tl.int32)
        rk0d = cntgt - Ksum
        pos = (rk0d + _F1).to(tl.float32)
        tl.store(YP + b * K + pos, tv, mask=(pos < _F0) & (pos >= _F0))
    # pass B: per-value slot(v) = cnt_gt(v)+1 + cnt_ge(v)-Ksum over the top-k; then ELU(v) = v - min(v, 0).
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        tv = tl.load(YP + b * K + j, mask=msk, other=_FI).to(tl.float32)
        cntgt = tl.zeros((BK,), tl.int32)
        for t in range(0, NB):
            tval = tl.load(YP + b * K + t, mask=(t < K), other=_FI).to(tl.float32)
            cntgt += (tl.where(tval > tv, _F1, _F0) + tl.where((tval == tv) & (t < j), _F1, _F0)).to(tl.int32)
        cntge = cntgt + (tl.where(tval == tv, _F1, _F0) + tl.where((tval == tv) & (t < j), _F1, _F0)).to(tl.int32)
        rk0d = cntge - Ksum
        slot = (cntgt + _F1 + rk0d).to(tl.float32)
        e = tl.where(slot < _F0, slot, _F0)
        y = (tv - e).to(tl.float32)
        tl.store(YP + b * K + j, y, mask=msk)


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
        NB = triton.cdiv(k, 128)
        BK = min(128, max(16, triton.next_power_of_2(N)))
        yp = torch.full((B * N,), float("-inf"), dtype=torch.float32, device=x.device)
        _topk_elu_kernel[(B,)](xflat, yp, k, N, NB, k, BK=BK)
        return yp.view(B, N)[:, :k].view(*x.shape[:-1], k)
