import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_topk_kernel(
    x_ptr, out_ptr,
    stride_xb, stride_xc,
    stride_ob, stride_ok,
    HW, C,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // HW
    hw = row % HW

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    # x[b, c, hw] at x_ptr + b*stride_xb + c*stride_xc + hw
    x_ptrs = x_ptr + b * stride_xb + offs_c * stride_xc + hw
    x_vals = tl.load(x_ptrs, mask=mask_c, other=float('-inf'))

    # log_softmax over C dim
    x_max = tl.max(x_vals, 0)
    x_shifted = x_vals - x_max
    exp_vals = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_vals, 0)
    log_sum_exp = tl.log(sum_exp)
    ls_vals = x_shifted - log_sum_exp
    # mask out padded lanes
    ls_vals = tl.where(mask_c, ls_vals, float('-inf'))

    # topk: extract K largest in descending order, one at a time
    out_base = out_ptr + b * stride_ob + hw
    vals = ls_vals
    for k_i in tl.static_range(K):
        cur_max = tl.max(vals, 0)
        idx = tl.argmax(vals, 0)
        is_selected = (offs_c == idx)
        vals = tl.where(is_selected, float('-inf'), vals)
        tl.store(out_base + k_i * stride_ok, cur_max)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        K = self.k

        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)

        stride_xb = C * HW
        stride_xc = HW
        stride_ob = K * HW
        stride_ok = HW

        BLOCK_C = triton.next_power_of_2(C)

        total_rows = B * HW
        _log_softmax_topk_kernel[(total_rows,)](
            x, out,
            stride_xb, stride_xc,
            stride_ob, stride_ok,
            HW, C,
            K=K,
            BLOCK_C=BLOCK_C,
        )
        return out
