import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_smooth_l1_elementwise(logits_ptr, targets_ptr, partials_ptr,
                               total_elements, num_blocks,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    logits = tl.load(logits_ptr + offsets, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offsets, mask=mask, other=0.0)

    # BCEWithLogitsLoss elementwise: max(x, 0) - x * z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(tl.exp(-abs_x) + 1.0)

    # Smooth L1 Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    smooth_l1_elem = tl.where(abs_diff < 1.0,
                              0.5 * diff * diff,
                              abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    block_sum = tl.sum(total_elem, axis=0)
    tl.store(partials_ptr + pid, block_sum)


@triton.jit
def _reduce_partials(partials_ptr, out_ptr, num_blocks, total_elements,
                     BLOCK_SIZE: tl.constexpr):
    # Single program reduces all partials
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_blocks
    partials = tl.load(partials_ptr + offsets, mask=mask, other=0.0)
    total = tl.sum(partials, axis=0)
    mean_val = total / total_elements.to(partials.dtype)
    tl.store(out_ptr, mean_val)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        total_elements = logits.numel()

        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)

        device = logits.device
        dtype = logits.dtype

        partials = torch.empty(num_blocks, dtype=dtype, device=device)
        out = torch.empty(1, dtype=dtype, device=device)

        _bce_smooth_l1_elementwise[(num_blocks,)](
            logits, targets, partials, total_elements, num_blocks,
            BLOCK_SIZE=BLOCK_SIZE
        )

        REDUCE_BLOCK = triton.next_power_of_2(max(num_blocks, 2))
        _reduce_partials[(1,)](
            partials, out, num_blocks, total_elements,
            BLOCK_SIZE=REDUCE_BLOCK
        )

        return out.reshape(())
