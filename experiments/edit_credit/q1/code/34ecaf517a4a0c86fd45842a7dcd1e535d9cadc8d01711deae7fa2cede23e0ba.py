import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_reduce_kernel(x_ptr, max_ptr, sum_ptr,
                                B, S, HW, WPC,
                                CS, BPC,
                                BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous [B, S, H, W].  F.softmax(x, dim=1) reduces over the S
    # (channel) axis; for a fixed (b, hw) the softmax is taken over the S
    # values whose addresses are HW apart (stride HW).
    #
    # The NPU caps the launch grid at 65535 programs and the per-program
    # uniform buffer at ~2**20 elements, so the whole [B, S, HW] reduction
    # cannot be one program.  We split the HW axis into WPC chunks (WPC <=
    # HW) and the S axis into chunks of CS channels.  Each program owns one
    # (b, hw-chunk, s-chunk) block of CS*WPC elements, reduces over the
    # in-chunk S axis, and folds the chunk result into the per-(b, hw)
    # running max/sum of tanh(x).
    pid_b  = tl.program_id(0)      # 0 .. B-1
    pid_sc = tl.program_id(1)      # 0 .. NS-1  (s-chunk index)
    pid_wc = tl.program_id(2)      # 0 .. NWC-1 (hw-chunk index)

    w0 = pid_wc * WPC
    s0 = pid_sc * CS
    offs_s = tl.arange(0, BLOCK_S)
    offs_w = tl.arange(0, BLOCK_HW)
    s = s0 + offs_s
    w = w0 + offs_w
    mask_s = s < S
    mask_w = w < HW
    mask = mask_s[:, None] & mask_w[None, :]

    # address for (b, s, hw):  b*S*HW + s*HW + hw
    offs = (pid_b * S + s[:, None]) * HW + w[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)
    cm = tl.max(y, 0)                          # [BLOCK_HW] chunk max over S
    ce = tl.sum(tl.exp(y - cm[None, :]), 0)    # [BLOCK_HW] chunk sum

    # fold into per-(b, hw) accumulators (order-independent)
    acc = pid_b * HW + w
    pm = tl.load(max_ptr + acc, mask=mask_w, other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask_w, other=0.0)
    new_m = tl.maximum(pm, cm)
    new_s = tl.where(
        new_m > pm,
        ce * tl.exp(pm - new_m),
        ps + ce,
    )
    tl.store(max_ptr + acc, new_m, mask=mask_w)
    tl.store(sum_ptr + acc, new_s, mask=mask_w)


@triton.jit
def _tanh_softmax_apply_kernel(x_ptr, out_ptr, max_ptr, sum_ptr,
                               B, S, HW, WPC,
                               CS, BPC,
                               BLOCK_S: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Normalize each element with the true full-S max/sum: exp(tanh - M) / Ss.
    pid_b  = tl.program_id(0)
    pid_sc = tl.program_id(1)
    pid_wc = tl.program_id(2)

    w0 = pid_wc * WPC
    s0 = pid_sc * CS
    offs_s = tl.arange(0, BLOCK_S)
    offs_w = tl.arange(0, BLOCK_HW)
    s = s0 + offs_s
    w = w0 + offs_w
    mask_s = s < S
    mask_w = w < HW
    mask = mask_s[:, None] & mask_w[None, :]

    offs = (pid_b * S + s[:, None]) * HW + w[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    y = tl.math.tanh(x)

    acc = pid_b * HW + w
    pm = tl.load(max_ptr + acc, mask=mask_w, other=float('-inf'))
    ps = tl.load(sum_ptr + acc, mask=mask_w, other=1.0)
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

        # choose per-program tile sizes so that (a) BLOCK_S*BLOCK_HW stays
        # under the per-program uniform-buffer limit and (b) the launch grid
        # (B, NS, NWC) stays under 65535 programs.
        CS = max(1, min(8, S))
        WPC = min(HW, max(1, 256 // B))
        NS = triton.cdiv(S, CS)
        NWC = triton.cdiv(HW, WPC)
        BPC = max(1, triton.next_power_of_2(B))
        BLOCK_S = max(1, triton.next_power_of_2(CS))
        BLOCK_HW = max(1, triton.next_power_of_2(WPC))
        mmax = torch.full((B * HW,), float('-inf'), dtype=x.dtype, device=x.device)
        msum = torch.zeros((B * HW,), dtype=x.dtype, device=x.device)
        grid = (B, NS, NWC)
        _tanh_softmax_reduce_kernel[grid](
            x, mmax, msum, B, S, HW, WPC, CS, BPC,
            BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        _tanh_softmax_apply_kernel[grid](
            x, out, mmax, msum, B, S, HW, WPC, CS, BPC,
            BLOCK_S=BLOCK_S, BLOCK_HW=BLOCK_HW,
        )
        return out
