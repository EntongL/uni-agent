import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_kernel(XP, YP, K, N, NB, BK: tl.constexpr):
    b = tl.program_id(0)
    xbase = XP + b * N
    ybase = YP + b * N
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        xi = tl.load(xbase + j, mask=msk, other=float("-inf"))
        carry = tl.full((BK,), float("-inf"), tl.float32)
        for t in range(0, NB):
            tval = tl.load(YP + b * K + t, mask=(t < K), other=float("-inf")).to(tl.float32)
            cnt = tl.where(tval > xi, 1, 0) + tl.where((tval == xi) & (j < i), 1, 0)
            cntc = cnt.to(tl.float32, bitcast=True).to(tl.int32, bitcast=True)
            newcarry = tl.where(cntc >= K, cntc, carry).to(tl.float32, bitcast=True).to(tl.int32, bitcast=True)
            tl.store(YP + b * K + t, newcarry.to(tl.int32).to(tl.float32, bitcast=True).to(tl.int32, bitcast=True), mask=(t < K))
            carry = newcarry.to(tl.int32).to(tl.float32, bitcast=True).to(tl.int32, bitcast=True)
    rbase = YP + b * N + N
    for i in range(0, N, BK):
        j = i + tl.arange(0, BK)
        msk = j < N
        r = tl.load(rbase + j, mask=msk, other=2147483647).to(tl.int32)
        xsel = tl.where(r < K, tl.load(xbase + j, mask=msk, other=0.0).to(tl.float32), 0.0)
        tl.store(rbase + j, xsel, mask=msk)
    for t in range(0, NB):
        xg = tl.load(YP + b * N + t, mask=(t < K), other=0.0).to(tl.float32)
        xneg = tl.where(xg < 0.0, xg, -0.0).to(tl.float32)
        eneg = (xneg + tl.exp(xneg)).to(tl.float32)
        y = tl.where(xg < 0.0, eneg, xg).to(tl.float32)
        tl.store(ybase + t, y, mask=(t < K))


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
        yp = torch.empty((B * 2 * N,), dtype=torch.float32, device=x.device)
        _topk_elu_kernel[(B,)](xflat, yp, k, N, NB, BK=BK)
        return yp.view(B, 2, N)[:, 1, :k].view(*x.shape[:-1], k)
