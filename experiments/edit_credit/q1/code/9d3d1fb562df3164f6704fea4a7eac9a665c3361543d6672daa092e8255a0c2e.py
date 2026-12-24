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

    logits = tl.load(logits_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    targets = tl.load(targets_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # BCEWithLogitsLoss elementwise: max(logits,0) - logits*targets + log(1+exp(-|logits|))
    abs_logits = tl.abs(logits)
    # numerically stable log(1 + exp(-|x|))
    log_term = tl.log(1.0 + tl.exp(-abs_logits))
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + log_term

    # Smooth L1 Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    # beta = 1.0
    smooth_l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_sum = tl.sum(total_elem, axis=0)
    total_sum = tl.sum(total_sum, axis=0)  # reduce to scalar

    # Store partial sum
    tile_idx = pid_m * tl.num_programs(1) + pid_n
    tl.store(out_ptr + tile_idx, total_sum)


@triton.jit
def _reduce_kernel(partial_ptr, out_ptr, num_partials,
                   BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_partials
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        logits = logits.contiguous()
        targets = targets.contiguous()

        BLOCK_M = 16
        BLOCK_N = 16

        num_m = triton.cdiv(M, BLOCK_M)
        num_n = triton.cdiv(N, BLOCK_N)
        num_partials = num_m * num_n

        partial = torch.empty(num_partials, device=logits.device, dtype=logits.dtype)
        output = torch.empty((), device=logits.device, dtype=logits.dtype)

        _bce_smooth_l1_kernel[(num_m, num_n)](
            logits, targets, partial,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        BLOCK_SIZE = triton.next_power_of_2(num_partials)
        _reduce_kernel[(1,)](
            partial, output, num_partials,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # mean reduction: divide by total number of elements
        result = output / (M * N)
        return result
