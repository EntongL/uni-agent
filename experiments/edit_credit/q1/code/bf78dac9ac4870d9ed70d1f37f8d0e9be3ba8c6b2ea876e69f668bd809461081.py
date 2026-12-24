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
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        xi = tl.load(xbase + j, mask=msk, other=_FI)
        csum = tl.zeros((BK,), tl.int32)
        for t in range(0, NB):
            tval = tl.load(YP + b * K + t, mask=(t < K), other=_FI).to(tl.float32)
            tcnt = tl.where(tval > xi, _F1, _F0) + tl.where((tval == xi) & (j < i), _F1, _F0)
            csum += tcnt.to(tl.float32, bitcast=True).to(tl.int32, bitcast=True)
        cntsum = tl.sum(csum, 0).to(tl.int32)
        rank0d = (cntsum - Ksum).to(tl.int32)
        tl.store(YP + b * K + rank0d, xi, mask=((rank0d < K) & (rank0d >= _F0)) & msk)
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        tsel = tl.load(ybase + j, mask=msk, other=_FI).to(tl.float32)
        xg = tl.where(tsel > _FI, tsel, tl.load(xbase + j, mask=msk, other=_FI)).to(tl.float32)
        eneg = (xg + tl.exp(xg)).to(tl.float32)
        y = tl.where(xg < _F0, eneg, xg).to(tl.float32)
        tl.store(ybase + j, y, mask=msk)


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
