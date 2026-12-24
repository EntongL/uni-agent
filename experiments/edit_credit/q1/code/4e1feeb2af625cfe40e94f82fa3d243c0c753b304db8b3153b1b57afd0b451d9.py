import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_fused_kernel(logits_ptr, targets_ptr, out_ptr,
                                total_elements,
                                BLOCK_SIZE: tl.constexpr):
    # Single program handles all elements in tiles
    acc = tl.zeros((BLOCK_SIZE,), dtype=logits_ptr.dtype.element_ty)
    for start in tl.range(0, total_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_elements
        logits = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
        targets = tl.load(targets_ptr + offsets, mask=mask, other=0.0)

        # BCEWithLogitsLoss elementwise: max(logits, 0) - logits * targets + log(1 + exp(-abs(logits)))
        abs_logits = tl.abs(logits)
        bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_logits))

        # SmoothL1Loss elementwise (beta=1.0): where(|diff| < 1, 0.5*diff^2, |diff|-0.5)
        diff = logits - targets
        abs_diff = tl.abs(diff)
        smooth_l1_elem = tl.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)

        total_elem = bce_elem + smooth_l1_elem
        # Zero out masked elements
        total_elem = tl.where(mask, total_elem, 0.0)
        acc += total_elem

    total_sum = tl.sum(acc, axis=0)
    result = total_sum / total_elements
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits_flat = logits.reshape(-1)
        targets_flat = targets.reshape(-1)
        total_elements = logits_flat.numel()

        result = torch.empty(1, dtype=logits.dtype, device=logits.device)

        BLOCK_SIZE = 1024
        _bce_smooth_l1_fused_kernel[(1,)](
            logits_flat, targets_flat, result,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return result.squeeze()
