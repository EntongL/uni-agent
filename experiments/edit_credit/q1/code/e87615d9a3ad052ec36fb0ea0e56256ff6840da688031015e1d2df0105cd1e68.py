import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    X, OUT,
    stride_xb, stride_xc, stride_xh, stride_xw,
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

    base = pid_b * stride_xb + h * stride_xh + w * stride_xw
    x_ptrs = base + c_offsets * stride_xc

    x_vals = tl.load(x_ptrs, mask=c_mask, other=float('-inf'))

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

    out_flat_base = pid_b * (K * H * W) + h * W + w
    out_stride_k = H * W

    result_vals = tl.zeros((BLOCK_K,), dtype=ls_vals.dtype)
    remaining = ls_vals
    # active starts as c_mask (valid positions are active)
    active = c_mask

    for ki in tl.range(0, K):
        masked_remaining = tl.where(active, remaining, float('-inf'))
        cur_max = tl.max(masked_remaining, axis=0)
        is_max = (masked_remaining == cur_max) & active
        result_vals = tl.where(k_offsets == ki, cur_max, result_vals)
        active = active & ~is_max

    out_k_ptrs = out_flat_base + k_offsets * out_stride_k
    tl.store(out_k_ptrs, result_vals, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.k

        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_K = triton.next_power_of_2(K)

        grid = (B, H * W)
        _logsoftmax_topk_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            B, C, H, W,
            K,
            BLOCK_C=BLOCK_C,
            BLOCK_K=BLOCK_K,
        )
        return out
