import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_reduce_kernel(X, Z, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    """Compute BCEWithLogitsLoss sum reduction, then store logical_not(mean) as bool."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask, other=0.0)
    z = tl.load(Z + offsets, mask=mask, other=0.0)

    # BCEWithLogitsLoss per-element: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(x)
    # log(1 + exp(-abs_x)) computed stably
    # For large abs_x, exp(-abs_x) ~ 0, so log(1+0) = 0
    # Use: log1p(exp(-abs_x)) but triton may not have log1p, use log(1 + exp(-abs_x))
    exp_neg_abs = tl.exp(-abs_x)
    log_term = tl.log(1.0 + exp_neg_abs)
    bce_elem = tl.maximum(x, 0.0) - x * z + log_term

    # Mask out invalid elements
    bce_elem = tl.where(mask, bce_elem, 0.0)

    total = tl.sum(bce_elem, axis=0)

    # Atomic add to accumulator
    tl.atomic_add(OUT + 0, total)


@triton.jit
def _logical_not_scalar_kernel(ACC, COUNT, OUT):
    """Read accumulated sum, compute mean, apply logical_not, store bool result."""
    total = tl.load(ACC + 0)
    count = tl.load(COUNT + 0)
    mean_val = total / count
    # logical_not: True if value is 0, False otherwise
    result = (mean_val == 0.0)
    tl.store(OUT + 0, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = logits.contiguous()
        z = targets.contiguous()
        n_elements = x.numel()

        # Accumulator for sum (float32)
        acc = torch.zeros(1, dtype=torch.float32, device=x.device)
        count_t = torch.tensor([float(n_elements)], dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _bce_reduce_kernel[(grid,)](x, z, acc, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        # Output: 0-dim bool tensor
        out = torch.empty(1, dtype=torch.bool, device=x.device)
        _logical_not_scalar_kernel[(1,)](acc, count_t, out)

        # Return 0-dim bool tensor to match reference
        return out.reshape(())
