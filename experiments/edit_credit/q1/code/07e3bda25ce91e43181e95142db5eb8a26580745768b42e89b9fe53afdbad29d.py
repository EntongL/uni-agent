import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_single_block(logits_ptr, targets_ptr, out_ptr,
                                total_elements,
                                BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    logits = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offsets, mask=mask, other=0.0)

    # BCEWithLogitsLoss elementwise: max(x, 0) - x * z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    # Use log1p(exp(-|x|)) for numerical stability
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

    # Smooth L1 Loss (beta=1.0, alpha=1.0):
    # if |x| < 1: 0.5 * x^2
    # else: |x| - 0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    smooth_l1_elem = tl.where(abs_diff < 1.0,
                              0.5 * diff * diff,
                              abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_elem = tl.where(mask, total_elem, 0.0)
    total_sum = tl.sum(total_elem, axis=0)

    mean_val = total_sum / total_elements
    tl.store(out_ptr, mean_val)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits_flat = logits.reshape(-1)
        targets_flat = targets.reshape(-1)
        total_elements = logits_flat.numel()

        out = torch.empty(1, device=logits.device, dtype=logits.dtype)

        # Use a single block that covers all elements
        BLOCK_SIZE = triton.next_power_of_2(total_elements)

        _bce_smooth_l1_single_block[(1,)](
            logits_flat, targets_flat, out,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if self.reduction == "mean":
            return out[0]
        else:
            # For sum reduction, multiply back
            return out[0] * total_elements
