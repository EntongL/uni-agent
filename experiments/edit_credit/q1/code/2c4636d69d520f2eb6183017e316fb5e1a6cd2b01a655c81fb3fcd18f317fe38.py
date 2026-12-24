import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, B, C, SGNSCAL, BM: tl.constexpr, BN: tl.constexpr):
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
        x = tl.load(ptrs, mask=m2, other=float('-inf'))
        mx = tl.max(x, 1)
        mnew = tl.maximum(mrow, mx)
        alpha = tl.exp(mrow - mnew)
        betas = tl.exp(x - mnew[:, None])
        srow = srow * alpha + tl.sum(betas, 1)
        mrow = mnew
    lse = mrow + tl.log(srow)

    offs_n = tl.arange(0, BN)
    cmask = offs_n < C
    ptrs = base + offs_n[None, :]
    m2 = rvalid[:, None] & cmask[None, :]
    x = tl.load(ptrs, mask=m2, other=0.0)
    ls = x - lse[:, None]  # <= 0 on real lanes
    mag = -ls  # > 0 on real lanes; on padded lanes ls=0-lse<0 too but masked
    # real lanes contribute log(mag); padded lanes contribute 0
    lmag = tl.where(cmask[None, :], tl.log(tl.maximum(mag, 1e-38)), 0.0)
    logmagsum = tl.sum(lmag, 1)
    prodv = SGNSCAL * tl.exp(logmagsum)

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
        sgn = 1.0 if (C % 2 == 0) else -1.0
        _logsoftmax_prod_kernel[grid](x, out, B, C, sgn, BM, BN)
        return out
