import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_bce_ptr, out_l1_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    logits = tl.load(logits_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    targets = tl.load(targets_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)

    # BCEWithLogitsLoss elementwise: max(x,0) - x*z + log(1+exp(-|x|))
    abs_x = tl.abs(logits)
    bce_elem = tl.maximum(logits, 0.) - logits * targets + tl.log(1. + tl.exp(-abs_x))

    # SmoothL1Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

    # Store elementwise results for reduction
    tl.store(out_bce_ptr + offs_m[:, None] * N + offs_n[None, :], bce_elem, mask=mask2d)
    tl.store(out_l1_ptr + offs_m[:, None] * N + offs_n[None, :], l1_elem, mask=mask2d)


@triton.jit
def _reduce_kernel(bce_ptr, l1_ptr, out_ptr, total_elements,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    bce_vals = tl.load(bce_ptr + offs, mask=mask, other=0.0)
    l1_vals = tl.load(l1_ptr + offs, mask=mask, other=0.0)

    bce_sum = tl.sum(bce_vals)
    l1_sum = tl.sum(l1_vals)

    # Atomic add to output scalar
    tl.atomic_add(out_ptr + 0, bce_sum)
    tl.atomic_add(out_ptr + 1, l1_sum)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N

        bce_elem = torch.empty_like(logits)
        l1_elem = torch.empty_like(logits)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bce_smooth_l1_kernel[grid](logits, targets, bce_elem, l1_elem, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # Reduce to scalar
        out = torch.zeros(2, device=logits.device, dtype=logits.dtype)
        BLOCK_SIZE = 1024
        reduce_grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _reduce_kernel[reduce_grid](bce_elem, l1_elem, out, total_elements,
                                    BLOCK_SIZE=BLOCK_SIZE)

        bce_loss = out[0] / total_elements
        l1_loss = out[1] / total_elements
        total_loss = bce_loss + l1_loss
        return total_loss
