import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_topk_kernel(
    X, OUT,
    batch_size, num_classes, hw,
    k: tl.constexpr,
    BLOCK_NC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # X layout: (batch_size, num_classes, hw)
    # For this row (pid_b, pid_hw), load num_classes values
    nc_offsets = tl.arange(0, BLOCK_NC)
    mask_nc = nc_offsets < num_classes

    # pointer: X[pid_b, nc, pid_hw] -> stride: nc*hw + pid_hw, batch offset: num_classes*hw
    x_ptrs = X + pid_b * (num_classes * hw) + nc_offsets * hw + pid_hw
    x_vals = tl.load(x_ptrs, mask=mask_nc, other=float('-inf'))

    # log_softmax over num_classes dim
    x_max = tl.max(x_vals, 0)
    # handle -inf max
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    x_shifted = x_vals - x_max
    # for -inf entries, exp gives 0
    x_exp = tl.exp(x_shifted)
    x_exp = tl.where(x_vals == float('-inf'), 0.0, x_exp)
    x_sum = tl.sum(x_exp, 0)
    # log_softmax = x - max - log(sum(exp))
    log_softmax_vals = x_shifted - tl.log(x_sum)
    log_softmax_vals = tl.where(mask_nc, log_softmax_vals, float('-inf'))

    # Now topk: select top k values from log_softmax_vals
    # We need to find top k values and their positions
    # Strategy: iteratively find max, record it, mask it out
    # For small k and num_classes this is fine

    # Initialize output with -inf
    k_offsets = tl.arange(0, BLOCK_K)
    mask_k = k_offsets < k

    # We'll do k iterations to find top-k
    # Keep a working copy
    work = log_softmax_vals  # shape (BLOCK_NC,)

    for ki in tl.static_range(k):
        # find max of work
        cur_max = tl.max(work, 0)
        # store to output
        out_val_ptrs = OUT + (pid_b * hw + pid_hw) * k + ki
        # OUT layout: (batch_size, k, hw) -> element (pid_b, ki, pid_hw)
        # offset = pid_b * (k * hw) + ki * hw + pid_hw
        out_ptrs = OUT + pid_b * (k * hw) + ki * hw + pid_hw
        tl.store(out_ptrs, cur_max)
        # mask out the max element (first occurrence)
        # find index of max
        is_max = (work == cur_max)
        # We need to zero out one occurrence. Use a trick: set to -inf at the max position
        # Since we want deterministic behavior matching torch.topk, we mask the first max
        # Use: subtract a tiny epsilon for elements equal to max, but only one
        # Simpler: create a mask that's True for first occurrence
        # cumsum trick: mark first True
        # For simplicity with small sizes, just set all max to -inf if unique,
        # but for ties torch.topk picks lower index first
        # Let's use: is_first_max = is_max & (nc_offsets == argmax_index)
        # Actually simpler: after storing, set work where work==cur_max to -inf
        # But if there are duplicates, we need to handle carefully
        # For now, mask all occurrences of the max value - this works when values are unique
        # For correctness with ties, we need index-aware masking
        # Use: only mask the minimum index among those equal to max
        max_idx = tl.argmax(work, 0)
        mask_this = (nc_offsets == max_idx)
        work = tl.where(mask_this, float('-inf'), work)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        batch_size, num_classes, height, width = x.shape
        hw = height * width
        k = self.k

        # Reshape to (batch_size, num_classes, hw)
        x_3d = x.reshape(batch_size, num_classes, hw)

        out = torch.empty((batch_size, k, height, width), device=x.device, dtype=x.dtype)
        out_3d = out.reshape(batch_size, k, hw)

        BLOCK_NC = triton.next_power_of_2(num_classes)
        BLOCK_K = triton.next_power_of_2(k)

        grid = (batch_size, hw)
        _logsoftmax_topk_kernel[grid](
            x_3d, out_3d,
            batch_size, num_classes, hw,
            k=k,
            BLOCK_NC=BLOCK_NC,
            BLOCK_K=BLOCK_K,
        )

        return out
