import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, B, C, BM: tl.constexpr, BN: tl.constexpr):
    pid_b = tl.program_id(0)
    rows = pid_b * BM + tl.arange(0, BM)
    rvalid = rows < B

    base = X + rows[:, None] * C
    mrow = tl.full((BM,), float('-inf'), dtype=tl.float32)
    srow = tl.zeros((BM,), dtype=tl.float32)
    for nf in tl.range(0, C, BN):
        offs_n = nf + tl.arange(0, BN)
        cmask = offs_n < C
        ptrs = base + offs_n[None, :]
        m2 = rvalid[:, None] & cmask[None, :]
        x = tl.load(ptrs, mask=m2, other=float('-inf')).to(tl.float32)
        mx = tl.max(x, 1)
        mnew = tl.maximum(mrow, mx)
        alpha = tl.exp((mrow - mnew).to(tl.float32))
        betas = tl.exp((x - mnew[:, None]).to(tl.float32))
        srow = srow * alpha + tl.sum(betas, 1)
        mrow = mnew
    lse = (mrow + tl.log(srow)).to(tl.float32)

    offs_n = tl.arange(0, BN)
    cmask = offs_n < C
    ptrs = base + offs_n[None, :]
    m2 = rvalid[:, None] & cmask[None, :]
    xr = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
    ls = (xr - lse[:, None]).to(tl.float32)
    mag = (-ls).to(tl.float32)
    lmag = tl.where(cmask[None, :], tl.log(mag), 0.0)
    logmagsum = tl.sum(lmag, 1)
    sgn = tl.where((C % 2) == 0, 1.0, -1.0)
    prodv = (sgn * tl.exp(logmagsum)).to(tl.float32)

    out_ptrs = OUT + rows
    tl.store(out_ptrs, prodv, mask=rvalid)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BN = max(16, triton.next_power_of_2(C))
        BM = 16
        grid = (triton.cdiv(B, BM),)
        _logsoftmax_prod_kernel[grid](x, out, B, C, BM, BN)
        return out
