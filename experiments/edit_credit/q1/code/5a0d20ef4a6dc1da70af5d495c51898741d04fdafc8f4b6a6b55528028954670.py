import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, B, C, BM: tl.constexpr, BN: tl.constexpr):
    pid_b = tl.program_id(0)
    rows = pid_b * BM + tl.arange(0, BM)
    rvalid = rows < B
    offs_n = tl.arange(0, BN)

    base = X + rows[:, None] * C
    acc_sumx = tl.zeros((BM,), dtype=tl.float32)
    mrow = tl.zeros((BM,), dtype=tl.float32) + float('-inf')
    srow = tl.zeros((BM,), dtype=tl.float32)

    for nf in tl.range(0, C, BN):
        cur = nf + offs_n
        cmask = cur < C
        ptrs = base + cur[None, :]
        m2 = rvalid[:, None] & cmask[None, :]
        x = tl.load(ptrs, mask=m2, other=float('-inf'))
        mx = tl.max(x, 1)
        mnew = tl.maximum(mrow, mx)
        alpha = tl.exp(mrow - mnew)
        betas = tl.exp(x - mnew[:, None])
        srow = srow * alpha + tl.sum(betas, 1)
        acc_sumx += tl.sum(tl.where(cmask[None, :], x, 0.0), 1)
        mrow = mnew

    logsum = tl.log(srow)
    res = acc_sumx - C * mrow - C * logsum
    out_ptrs = OUT + rows
    tl.store(out_ptrs, res, mask=rvalid)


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
