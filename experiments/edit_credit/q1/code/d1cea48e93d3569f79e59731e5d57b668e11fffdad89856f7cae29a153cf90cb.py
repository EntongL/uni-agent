import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_fused_kernel(logits_ptr, targets_ptr, out_ptr,
                                total_elements,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    logits = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offs, mask=mask, other=0.0)

    # BCEWithLogitsLoss elementwise: max(logits,0) - logits*targets + log(1+exp(-|logits|))
    abs_logits = tl.abs(logits)
    log_term = tl.log(1.0 + tl.exp(-abs_logits))
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + log_term

    # Smooth L1 Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    smooth_l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    # Mask out-of-bounds elements
    total_elem = tl.where(mask, total_elem, 0.0)
    tile_sum = tl.sum(total_elem)

    # Atomic add to output
    tl.atomic_add(out_ptr, tile_sum)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        M, N = logits.shape
        total_elements = M * N
        logits_flat = logits.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        # Initialize output to zero
        acc = torch.zeros(1, device=logits.device, dtype=logits.dtype)

        _bce_smooth_l1_fused_kernel[grid](
            logits_flat, targets_flat, acc,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        result = acc[0] / total_elements
        return result
