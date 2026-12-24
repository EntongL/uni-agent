import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_reduce_kernel(x_ptr, max_ptr, sum_ptr,
                                BS, HW, CS,
                                BLOCK_BS: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous [B, S, H, W].  F.softmax(x, dim=1) reduces over the S
    # (channel) axis; for a fixed (b, hw) the softmax is taken over the S
    # values whose addresses are HW apart (stride HW).
    #
    # The NPU caps the launch grid at 65535 programs and Triton caps a
    # per-program tensor at 2**20 elements, so the whole [B, S, HW] reduction
    # cannot be one program.  For a fixed hw the S values across b are a
    # contiguous block of B*S*HW (stride HW across s is contiguous across b),
    # so we tile it as [B*S, HW]: reduce over the flattened (b,s) axis, keep HW
    # as the per-hw column.  We split that axis into chunks of CS channels;
    # each program owns one (s-chunk, hw) and folds it into the per-(b, hw)
    # running max/sum of tanh(x).
    pid_hw = tl.program_id(0)      # 0 .. HW-1  (h*W + w)
    pid_sc = tl.program_id(1)      # 0 .. NS-1  (s-chunk index)

    s0 = pid_sc * CS
    offs_bs = tl.arange(0, BLOCK_BS)
    offs_hw = tl.arange(0, BLOCK_HW)
    bs = s0 * HW + offs_bs
    mask_bs = bs < BS * HW
    mask_hw = offs_hw < HW
    mask = mask_bs[:, None] & mask_hw[None, :]

    # address for (b, s, hw):  b*S*HW + s*HW + hw  ==  bs*HW + hw
    offs = bs[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    cm = tl.max(y, 0)                          # [BLOCK_HW] chunk max over (b,s)
    ce = tl.sum(tl.exp(y - cm[None, :]), 0)    # [BLOCK_HW] chunk sum

    # fold into per-(b, hw) accumulators (order-independent)
    acc = offs_bs[:, None] + offs_hw[None, :]
    pm = tl.load(max_ptr + acc, mask=mask, other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask, other=0.0)
    new_m = tl.maximum(pm, cm[None, :])
    new_s = tl.where(
        new_m > pm,
        ce[None, :] * tl.exp(pm - new_m),
        ps + ce[None, :],
    )
    tl.store(max_ptr + acc, new_m, mask=mask)
    tl.store(sum_ptr + acc, new_s, mask=mask)


@triton.jit
def _tanh_softmax_apply_kernel(x_ptr, out_ptr, max_ptr, sum_ptr,
                               BS, HW, CS,
                               BLOCK_BS: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Normalize each element with the true full-S max/sum: exp(tanh - M) / Ss.
    pid_hw = tl.program_id(0)
    pid_sc = tl.program_id(1)

    s0 = pid_sc * CS
    offs_bs = tl.arange(0, BLOCK_BS)
    offs_hw = tl.arange(0, BLOCK_HW)
    bs = s0 * HW + offs_bs
    mask_bs = bs < BS * HW
    mask_hw = offs_hw < HW
    mask = mask_bs[:, None] & mask_hw[None, :]

    offs = bs[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)

    acc = offs_bs[:, None] + offs_hw[None, :]
    pm = tl.load(max_ptr + acc, mask=mask, other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask, other=1.0)
    res = tl.exp(y - pm[None, :]) / ps[None, :]
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S, H, W = x.shape
        HW = H * W
        BS = B * S
        out = torch.empty_like(x)
        # choose CS so that BLOCK_BS*BLOCK_HW stays within the numel cap
        CS = min(S, max(1, 64 // B))
        NS = triton.cdiv(S, CS)
        BLOCK_BS = max(1, triton.next_power_of_2(B * CS))
        BLOCK_HW = max(1, triton.next_power_of_2(HW))
        mmax = torch.full((BS * HW,), float('-inf'), dtype=x.dtype, device=x.device)
        msum = torch.zeros((BS * HW,), dtype=x.dtype, device=x.device)
        grid = (HW, NS)
        _tanh_softmax_reduce_kernel[grid](
            x, mmax, msum, BS, HW, CS,
            BLOCK_BS=BLOCK_BS, BLOCK_HW=BLOCK_HW,
        )
        _tanh_softmax_apply_kernel[grid](
            x, out, mmax, msum, BS, HW, CS,
            BLOCK_BS=BLOCK_BS, BLOCK_HW=BLOCK_HW,
        )
        return out
