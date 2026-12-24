import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    l_ptrs = logits_ptr + offs_m[:, None] * N + offs_n[None, :]
    t_ptrs = targets_ptr + offs_m[:, None] * N + offs_n[None, :]

    logits = tl.load(l_ptrs, mask=mask2d, other=0.0)
    targets = tl.load(t_ptrs, mask=mask2d, other=0.0)

    # BCEWithLogitsLoss elementwise: max(z,0) - z*t + log(1+exp(-|z|))
    abs_z = tl.abs(logits)
    # numerically stable: max(z,0) - z*t + log(1+exp(-|z|))
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_z))

    # Smooth L1 Loss elementwise (beta=1.0):
    # if |x-y| < 1: 0.5*(x-y)^2
    # else: |x-y| - 0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    # beta = 1.0
    sl1_quad = 0.5 * diff * diff
    sl1_lin = abs_diff - 0.5
    sl1_elem = tl.where(abs_diff < 1.0, sl1_quad, sl1_lin)

    total_elem = bce_elem + sl1_elem

    # Store elementwise results for reduction
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, total_elem, mask=mask2d)


@triton.jit
def _reduce_sum_kernel(inp_ptr, out_ptr, total_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    vals = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    # Only one program reduces further via atomic or we use a single-block approach
    # For simplicity, use a single program that loops
    tl.store(out_ptr + pid, s)


@triton.jit
def _final_reduce_kernel(partial_ptr, out_ptr, num_partials, total_elements,
                         BLOCK_SIZE: tl.constexpr):
    # Single program sums all partials and divides by total_elements
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_partials
    partials = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(partials)
    result = total / total_elements
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N

        # Elementwise kernel
        BLOCK_M = 16
        BLOCK_N = 16
        grid_elem = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        elem_out = torch.empty((M, N), device=logits.device, dtype=logits.dtype)
        _bce_smooth_l1_kernel[(grid_elem)](
            logits, targets, elem_out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )

        # Reduction: sum all elements then divide by total_elements
        # Use a simple approach: reshape and use triton sum
        BLOCK_RED = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_RED)
        # Ensure num_blocks is manageable
        partials = torch.empty((num_blocks,), device=logits.device, dtype=logits.dtype)
        _reduce_sum_kernel[(num_blocks,)](
            elem_out, partials, total_elements,
            BLOCK_SIZE=BLOCK_RED
        )

        # Final reduction
        result = torch.empty((1,), device=logits.device, dtype=logits.dtype)
        BLOCK_FINAL = triton.next_power_of_2(num_blocks)
        _final_reduce_kernel[(1,)](
            partials, result, num_blocks, total_elements,
            BLOCK_SIZE=BLOCK_FINAL
        )

        return result[0]
