import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    X, OUT,
    B, C, H, W,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    h = pid_hw // W
    w = pid_hw % W

    c_offsets = tl.arange(0, BLOCK_C)
    c_mask = c_offsets < C

    hw = H * W
    x_flat_base = pid_b * C * hw + h * W + w
    x_offsets = x_flat_base + c_offsets * hw

    x_vals = tl.load(X + x_offsets, mask=c_mask, other=float('-inf'))

    # log_softmax over C dim
    max_val = tl.max(x_vals, axis=0)
    x_shifted = x_vals - max_val
    exp_vals = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_vals, axis=0)
    log_sum_exp = tl.log(sum_exp)
    ls_vals = x_shifted - log_sum_exp

    # Topk via rank: for each position i, rank = count of j where ls_vals[j] > ls_vals[i]
    # or (ls_vals[j] == ls_vals[i] and j < i) for tie-breaking
    # Then top-K are those with rank < K
    # But we need to output them sorted descending like torch.topk

    # Alternative: iterative extraction with constexpr K (fully unrolled)
    k_offsets = tl.arange(0, BLOCK_K)
    k_mask = k_offsets < K

    out_flat_base = pid_b * K * hw + h * W + w
    out_offsets = out_flat_base + k_offsets * hw

    result_vals = tl.zeros((BLOCK_K,), dtype=ls_vals.dtype)
    remaining = ls_vals
    active = c_mask

    for ki in tl.static_range(K):
        masked_remaining = tl.where(active, remaining, float('-inf'))
        cur_max = tl.max(masked_remaining, axis=0)
        is_max = (masked_remaining == cur_max) & active
        # Select first max only: use cumsum trick or just accept first
        # For tie-breaking matching torch.topk (which picks lower index first):
        # We need to zero out all but the first occurrence
        # cumsum of is_max, keep only where cumsum == 1
        cs = tl.cumsum(is_max.to(tl.int32), axis=0)
        first_max = is_max & (cs == 1)
        result_vals = tl.where(k_offsets == ki, cur_max, result_vals)
        active = active & ~first_max

    tl.store(OUT + out_offsets, result_vals, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.k

        x = x.contiguous()
        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (B, H * W)
        _logsoftmax_topk_kernel[grid](
            x, out,
            B, C, H, W,
            K=K,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
        )
        return out
