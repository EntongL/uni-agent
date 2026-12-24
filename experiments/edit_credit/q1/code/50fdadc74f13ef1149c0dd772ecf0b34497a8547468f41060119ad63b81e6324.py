import torch
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_kernel(logits_ptr, targets_ptr, out_ptr,
                          total_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    logits = tl.load(logits_ptr + offsets, mask=mask)
    targets = tl.load(targets_ptr + offsets, mask=mask)

    # BCEWithLogitsLoss elementwise: max(x, 0) - x * z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

    # Smooth L1 Loss (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5, where x = logits - targets
    diff = logits - targets
    abs_diff = tl.abs(diff)
    # beta = 1.0
    smooth_l1_elem = tl.where(abs_diff < 1.0,
                              0.5 * diff * diff,
                              abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    total_sum = tl.sum(total_elem, axis=0)

    # Atomic add to accumulator
    tl.atomic_add(out_ptr, total_sum)


class ModelNew(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        original_shape = logits.shape
        logits_flat = logits.reshape(-1)
        targets_flat = targets.reshape(-1)
        total_elements = logits_flat.numel()

        # Initialize output accumulator to zero
        out = torch.zeros(1, device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _bce_smooth_l1_kernel[grid](
            logits_flat, targets_flat, out,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        if self.reduction == "mean":
            result = out[0] / total_elements
        else:
            result = out[0]

        return result.reshape(())
