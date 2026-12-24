import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_reduce_kernel(x_ptr, max_ptr, sum_ptr,
                                B, S, HW,
                                CS,
                                BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous [B, S, H, W].  F.softmax(x, dim=1) reduces over the S
    # (channel) axis; for a fixed (b, hw) the softmax is taken over the S
    # values whose addresses are HW apart (stride HW).
    #
    # The NPU caps the launch grid at 65535 programs and Triton caps a
    # per-program tensor at 2**20 elements, so the whole [B, S, HW] reduction
    # cannot be one program.  We split the S axis into chunks of CS channels;
    # each program owns one (s-chunk, hw) and folds every b over that chunk
    # into the per-(b, hw) running max/sum of tanh(x).
    pid_hw = tl.program_id(0)      # 0 .. HW-1  (h*W + w)
    pid_sc = tl.program_id(1)      # 0 .. NS-1  (s-chunk index)

    s0 = pid_sc * CS
    offs_b = tl.arange(0, BLOCK_B)
    offs_sc = tl.arange(0, BLOCK_S)
    offs_hw = tl.arange(0, BLOCK_HW)
    s = s0 + offs_sc
    mask_b = offs_b < B
    mask_s = s < S
    mask_hw = offs_hw < HW
    mask = mask_b[:, :, None] & mask_s[:, None, :] & mask_hw[None, None, :]

    # address for (b, s, hw):  b*S*HW + s*HW + hw
    offs = (offs_b[:, None, None] * S + s[None, :, None]) * HW + offs_hw[None, None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    cm = tl.max(y, 1)                       # [BLOCK_B, BLOCK_HW] chunk max over S
    ce = tl.sum(tl.exp(y - cm[:, :, None]), 1)   # [BLOCK_B, BLOCK_HW] chunk sum

    acc = offs_b[:, None] * HW + offs_hw[None, :]
    pm = tl.load(max_ptr + acc, mask=mask_b[:, None] & mask_hw[None, :], other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask_b[:, None] & mask_hw[None, :], other=0.0)
    new_m = tl.maximum(pm, cm)
    new_s = tl.where(
        new_m > pm,
        ce * tl.exp(pm - new_m),
        ps + ce,
    )
    tl.store(max_ptr + acc, new_m, mask=mask_b[:, None] & mask_hw[None, :])
    tl.store(sum_ptr + acc, new_s, mask=mask_b[:, None] & mask_hw[None, :])


@triton.jit
def _tanh_softmax_apply_kernel(x_ptr, out_ptr, max_ptr, sum_ptr,
                               B, S, HW,
                               CS,
                               BLOCK_B: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Normalize each element with the true full-S max/sum: exp(tanh - M) / Ss.
    pid_hw = tl.program_id(0)
    pid_sc = tl.program_id(1)

    s0 = pid_sc * CS
    offs_b = tl.arange(0, BLOCK_B)
    offs_sc = tl.arange(0, BLOCK_S)
    offs_hw = tl.arange(0, BLOCK_HW)
    s = s0 + offs_sc
    mask_b = offs_b < B
    mask_s = s < S
    mask_hw = offs_hw < HW
    mask = mask_b[:, :, None] & mask_s[:, None, :] & mask_hw[None, None, :]

    offs = (offs_b[:, None, None] * S + s[None, :, None]) * HW + offs_hw[None, None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)

    acc = offs_b[:, None] * HW + offs_hw[None, :]
    pm = tl.load(max_ptr + acc, mask=mask_b[:, None] & mask_hw[None, :], other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask_b[:, None] & mask_hw[None, :], other=1.0)
    res = tl.exp(y - pm[:, :, None]) / ps[:, :, None]
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        CS = max(1, min(128, S))             # channels per program block
        NS = triton.cdiv(S, CS)
        BLOCK_B = max(1, triton.next_power_of_2(B))
        BLOCK_S = max(1, triton.next_power_of_2(CS))
        BLOCK_HW = max(1, triton.next_power_of_2(HW))
        mmax = torch.full((B * HW,), float('-inf'), dtype=x.dtype, device=x.device)
        msum = torch.zeros((B * HW,), dtype=x.dtype, device=x.device)
        grid = (HW, NS)
        _tanh_softmax_reduce_kernel[grid](
            x, mmax, msum, B, S, HW, CS,
            BLOCK_B=BLOCK_B, BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        _tanh_softmax_apply_kernel[grid](
            x, out, mmax, msum, B, S, HW, CS,
            BLOCK_B=BLOCK_B, BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        return out
