import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cp_fused(X, Wgt, Bias, Out, eps, C, hw,
                 BLOCK_C: tl.constexpr, HWB: tl.constexpr, NB: tl.constexpr):
    b = tl.program_id(0)
    co = tl.arange(0, BLOCK_C)
    cvec = co  # [BLOCK_C]
    cmask = cvec < C

    wgt = tl.load(Wgt + cvec, mask=cmask, other=0.0).to(tl.float32)
    bsz = tl.load(Bias + cvec, mask=cmask, other=0.0).to(tl.float32)

    nf = hw.to(tl.float32)

    # ---- Phase 1: per-channel stats over full hw ----
    sumv = tl.zeros((BLOCK_C,), dtype=tl.float32)
    ssv = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for k in tl.static_range(NB):
        hi = k * HWB + tl.arange(0, HWB)
        hmask = hi < hw
        m2 = cmask[:, None] & hmask[None, :]
        ptr = X + (b * C + cvec[:, None]) * hw + hi[None, :]
        v = tl.load(ptr, mask=m2, other=0.0).to(tl.float32)
        sumv += tl.sum(v, axis=1)
        ssv += tl.sum(v * v, axis=1)

    mean_c = sumv / nf                       # [BLOCK_C]
    var_c = ssv / nf - mean_c * mean_c
    rstd_c = 1.0 / tl.sqrt(var_c + eps)

    # ---- Phase 2: normalize, cumprod over C, store ----
    for k in tl.static_range(NB):
        hi = k * HWB + tl.arange(0, HWB)
        hmask = hi < hw
        m2 = cmask[:, None] & hmask[None, :]
        ptr = X + (b * C + cvec[:, None]) * hw + hi[None, :]
        v = tl.load(ptr, mask=m2, other=0.0).to(tl.float32)
        Y = (v - mean_c[:, None]) * rstd_c[:, None] * wgt[:, None] + bsz[:, None]

        # inclusive prefix product along axis 0 (channel), independent per hi
        R = tl.full((BLOCK_C, HWB), 1.0, dtype=tl.float32)
        for cj in tl.static_range(BLOCK_C):
            rowvec = tl.sum(tl.where(cvec[:, None] == cj, Y, 0.0), axis=0)  # [HWB]
            Bt = tl.where(cvec[:, None] >= cj, rowvec[None, :], 1.0)        # [BLOCK_C, HWB]
            R = R * Bt

        optr = Out + (b * C + cvec[:, None]) * hw + hi[None, :]
        tl.store(optr, R.to(Out.dtype.element_ty), mask=m2)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_channels, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        hw = H * W
        out = torch.empty_like(x)

        BLOCK_C = triton.next_power_of_2(C)
        HWB = 256
        if triton.next_power_of_2(hw) < HWB:
            HWB = triton.next_power_of_2(hw)
        NB = triton.cdiv(hw, HWB)

        _gn_cp_fused[(B,)](x, self.weight, self.bias, out, self.eps, C, hw,
                           BLOCK_C=BLOCK_C, HWB=HWB, NB=NB)
        return out
