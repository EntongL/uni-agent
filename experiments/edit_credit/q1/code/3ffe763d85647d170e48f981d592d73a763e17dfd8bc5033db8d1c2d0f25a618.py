import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    X, OUT,
    B, C, H, W,
    K,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    h = pid_hw // W
    w = pid_hw % W

    c_offsets = tl.arange(0, BLOCK_C)
    c_mask = c_offsets < C

    # X shape: (B, C, H, W) contiguous
    # flat index for x[b, c, h, w] = ((b * C + c) * H + h) * W + w
    # For fixed b, h, w: offset = (b * C * H * W) + c * (H * W) + h * W + w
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

    # Iterative topk: find top K values
    k_offsets = tl.arange(0, BLOCK_K)
    k_mask = k_offsets < K

    # OUT shape: (B, K, H, W) contiguous
    # flat index for out[b, k, h, w] = ((b * K + k) * H + h) * W + w
    out_flat_base = pid_b * K * hw + h * W + w
    out_offsets = out_flat_base + k_offsets * hw

    result_vals = tl.zeros((BLOCK_K,), dtype=ls_vals.dtype)
    remaining = ls_vals
    active = c_mask

    for ki in tl.range(0, K):
        masked_remaining = tl.where(active, remaining, float('-inf'))
        cur_max = tl.max(masked_remaining, axis=0)
        is_max = (masked_remaining == cur_max) & active
        result_vals = tl.where(k_offsets == ki, cur_max, result_vals)
        active = active & ~is_max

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
            K,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
        )
        return out
