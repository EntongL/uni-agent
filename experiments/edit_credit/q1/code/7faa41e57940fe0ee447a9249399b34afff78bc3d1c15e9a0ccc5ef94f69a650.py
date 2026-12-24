import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(LOGITS_PTR, TARGETS_PTR, OUT_PTR,
                          total_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    logits = tl.load(LOGITS_PTR + offsets, mask=mask)
    targets = tl.load(TARGETS_PTR + offsets, mask=mask)

    # BCEWithLogitsLoss elementwise:
    # max(logits, 0) - logits * targets + log(1 + exp(-abs(logits)))
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-tl.abs(logits)))

    # Smooth L1 Loss elementwise (beta=1.0):
    # diff = logits - targets
    # where(|diff| < 1, 0.5 * diff^2, |diff| - 0.5)
    diff = logits - targets
    abs_diff = tl.abs(diff)
    smooth_l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_elem = tl.where(mask, total_elem, 0.0)

    # Sum within block
    block_sum = tl.sum(total_elem, axis=0)

    # Atomic add to output
    tl.atomic_add(OUT_PTR, block_sum)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        total_elements = logits.numel()

        # Allocate output scalar initialized to 0
        out = torch.zeros(1, device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _bce_smooth_l1_kernel[grid](
            logits, targets, out,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Divide by total elements for mean reduction
        result = out[0] / total_elements
        return result
