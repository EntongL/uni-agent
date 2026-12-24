import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, B, C, BM: tl.constexpr, BN: tl.constexpr):
    pid_b = tl.program_id(0)
    rows = pid_b * BM + tl.arange(0, BM)
    rvalid = rows < B

    # Pass 1: row max and sumexp for stable logsumexp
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
    lse = mrow + tl.log(srow)  # logsumexp per row

    # Pass 2: prod over c of log_softmax = x_c - lse
    prodv = tl.full((BM,), 1.0, dtype=tl.float32)
    for nf in tl.range(0, C, BN):
        offs_n = nf + tl.arange(0, BN)
        cmask = offs_n < C
        ptrs = base + offs_n[None, :]
        m2 = rvalid[:, None] & cmask[None, :]
        x = tl.load(ptrs, mask=m2, other=0.0)
        ls = x - lse[:, None]
        # product over valid n only; masked lanes contribute factor 1
        fac = tl.where(cmask[None, :], ls, 1.0)
        prodv = prodv * tl.prod(fac, 1)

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
