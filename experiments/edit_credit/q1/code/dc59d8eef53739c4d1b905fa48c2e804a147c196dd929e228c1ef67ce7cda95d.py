import torch
import torch.nn as nn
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
    bce_elem = tl.maximum(logits, 0.0) - logits * targets + tl.log(tl.exp(-abs_x) + 1.0)

    # Smooth L1 Loss elementwise (beta=1.0): 0.5*x^2 if |x|<1 else |x|-0.5
    diff = logits - targets
    abs_diff = tl.abs(diff)
    # beta = 1.0
    smooth_l1_elem = tl.where(abs_diff < 1.0,
                              0.5 * diff * diff,
                              abs_diff - 0.5)

    total_elem = bce_elem + smooth_l1_elem
    tl.store(out_ptr + offsets, total_elem, mask=mask)


@triton.jit
def _reduce_sum_kernel(inp_ptr, out_ptr, total_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Single program reduces all elements
    total = tl.zeros((BLOCK_SIZE,), dtype=inp_ptr.dtype.element_ty)
    for start in range(0, total_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_elements
        vals = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
        total += vals
    result = tl.sum(total)
    tl.store(out_ptr, result / total_elements)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        total_elements = logits.numel()
        out_shape = logits.shape

        # Elementwise computation
        elem_out = torch.empty(out_shape, dtype=logits.dtype, device=logits.device)
        BLOCK_SIZE_EW = 1024
        grid_ew = (triton.cdiv(total_elements, BLOCK_SIZE_EW),)
        _bce_smooth_l1_kernel[grid_ew](logits, targets, elem_out, total_elements,
                                       BLOCK_SIZE=BLOCK_SIZE_EW)

        # Reduction (mean)
        result = torch.empty((), dtype=logits.dtype, device=logits.device)
        BLOCK_SIZE_RED = 1024
        _reduce_sum_kernel[(1,)](elem_out, result, total_elements,
                                 BLOCK_SIZE=BLOCK_SIZE_RED)
        return result
