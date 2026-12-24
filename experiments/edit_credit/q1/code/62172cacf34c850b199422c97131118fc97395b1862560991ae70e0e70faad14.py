import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_logsoftmax_topk_kernel(
    x_ptr, out_ptr,
    B, C, HW,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
):
    """
    Fused log_softmax + topk kernel.
    x: (B, C, HW) contiguous
    out: (B, K, HW) contiguous
    log_softmax along dim=1 (C), then topk K along dim=1.

    Each program handles one (b, hw) column.
    """
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    if pid_hw >= HW:
        return

    c_idx = tl.arange(0, BLOCK_SIZE)
    c_mask = c_idx < C

    # x[b, c, hw] at x_ptr + (b * C + c) * HW + hw
    x_vals = tl.load(x_ptr + (pid_b * C + c_idx) * HW + pid_hw, mask=c_mask, other=float('-inf'))

    # log_softmax along C
    m = tl.max(x_vals, 0)
    e = tl.exp(x_vals - m)
    s = tl.sum(e, 0)
    log_s = tl.log(s)
    ls = x_vals - m - log_s

    # Iterative top-K extraction
    vals = ls
    active = tl.where(c_mask, 1.0, 0.0)

    for k_i in tl.static_range(K):
        masked_vals = tl.where(active > 0.5, vals, float('-inf'))
        cur_max = tl.max(masked_vals, 0)
        tl.store(out_ptr + (pid_b * K + k_i) * HW + pid_hw, cur_max)
        # Deactivate the first position achieving cur_max (tie-break by index)
        hit = (vals == cur_max) & (active > 0.5)
        hit_cum = tl.cumsum(hit.to(tl.int32), 0)
        first_hit = (hit_cum == 1) & hit
        active = tl.where(first_hit, 0.0, active)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.k
        HW = H * W

        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(C)

        grid = (B, HW)
        _fused_logsoftmax_topk_kernel[grid](
            x, out,
            B, C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
            K=K,
        )
        return out
