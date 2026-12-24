import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_reduce_kernel(x_ptr, max_ptr, sum_ptr,
                                S, HW,
                                CS,
                                BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous [B, S, H, W].  F.softmax(x, dim=1) reduces over the S
    # (channel) axis: for a fixed (b, hw) the softmax is taken over the S
    # values whose addresses are HW apart (stride HW).
    #
    # The NPU caps the launch grid at 65535 programs AND Triton caps a
    # per-program tensor at 2**20 elements, so the whole [B, S, HW] reduction
    # cannot be one program.  We split the S axis into chunks of CS channels.
    # Each program owns one (b, hw, s-chunk) block of CS*HW elements and folds
    # it into the per-(b,hw) running max/sum of tanh(x).
    pid_hw = tl.program_id(0)      # 0 .. HW-1  (h*W + w)
    pid_b  = tl.program_id(1)      # 0 .. B-1
    pid_sc = tl.program_id(2)      # 0 .. NS-1  (s-chunk index)

    s0 = pid_sc * CS
    offs_sc = tl.arange(0, BLOCK_S)
    offs_hw = tl.arange(0, BLOCK_HW)
    s = s0 + offs_sc
    mask_s = s < S
    mask_hw = offs_hw < HW
    mask = mask_s[:, None] & mask_hw[None, :]

    # address for (b, s, hw):  b*S*HW + s*HW + hw
    offs = (pid_b * S + s[:, None]) * HW + offs_hw[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    cm = tl.max(y, 0)              # [BLOCK_HW] chunk max over the S axis
    ce = tl.sum(tl.exp(y - cm[None, :]), 0)   # [BLOCK_HW] chunk sum

    # accumulate across chunks (order-independent) into per-(b,hw) scalars.
    acc = pid_b * HW + pid_hw
    pm = tl.load(max_ptr + acc, mask=mask_hw)
    ps = tl.load(sum_ptr + acc, mask=mask_hw, other=0.0)
    new_m = tl.maximum(pm, cm)
    new_s = tl.where(
        new_m > pm,
        ce * tl.exp(pm - new_m),
        ps + ce,
    )
    tl.store(max_ptr + acc, new_m, mask=mask_hw)
    tl.store(sum_ptr + acc, new_s, mask=mask_hw)


@triton.jit
def _tanh_softmax_apply_kernel(x_ptr, out_ptr, max_ptr, sum_ptr,
                               S, HW,
                               CS,
                               BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Normalize each element with the true full-S max/sum: exp(tanh - M) / Ss.
    pid_hw = tl.program_id(0)
    pid_b  = tl.program_id(1)
    pid_sc = tl.program_id(2)

    s0 = pid_sc * CS
    offs_sc = tl.arange(0, BLOCK_S)
    offs_hw = tl.arange(0, BLOCK_HW)
    s = s0 + offs_sc
    mask_s = s < S
    mask_hw = offs_hw < HW
    mask = mask_s[:, None] & mask_hw[None, :]

    offs = (pid_b * S + s[:, None]) * HW + offs_hw[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)

    acc = pid_b * HW + pid_hw
    pm = tl.load(max_ptr + acc, mask=mask_hw, other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask_hw, other=1.0)
    res = tl.exp(y - pm[None, :]) / ps[None, :]
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        CS = 128                                   # channels per program block
        NS = triton.cdiv(S, CS)
        BLOCK_S = max(1, triton.next_power_of_2(CS))
        BLOCK_HW = max(1, triton.next_power_of_2(HW))
        mmax = torch.full((B * HW,), float('-inf'), dtype=x.dtype, device=x.device)
        msum = torch.zeros((B * HW,), dtype=x.dtype, device=x.device)
        grid = (HW, B, NS)
        _tanh_softmax_reduce_kernel[grid](
            x, mmax, msum, S, HW, CS,
            BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        _tanh_softmax_apply_kernel[grid](
            x, out, mmax, msum, S, HW, CS,
            BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        return out
