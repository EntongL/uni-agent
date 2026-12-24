import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_and_not_kernel(X, Z, OUT, N_F, BLOCK_SIZE: tl.constexpr):
    """Single-kernel: compute BCEWithLogitsLoss mean over all elements, then logical_not, store bool scalar."""
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_F

    x = tl.load(X + offsets, mask=mask, other=0.0)
    z = tl.load(Z + offsets, mask=mask, other=0.0)

    # BCEWithLogitsLoss per-element: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(x)
    exp_neg_abs = tl.exp(-abs_x)
    log_term = tl.log(1.0 + exp_neg_abs)
    bce_elem = tl.maximum(x, 0.0) - x * z + log_term

    bce_elem = tl.where(mask, bce_elem, 0.0)
    total = tl.sum(bce_elem, axis=0)
    mean_val = total / N_F

    # logical_not on scalar float: True iff value is exactly 0.0
    result = (mean_val == 0.0)
    tl.store(OUT, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = logits.contiguous()
        z = targets.contiguous()
        n_elements = x.numel()
        n_float = float(n_elements)

        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16

        out = torch.zeros(1, dtype=torch.bool, device=x.device)

        _bce_and_not_kernel[(1, 1, 1)](x, z, out, n_float, BLOCK_SIZE=BLOCK_SIZE)

        return out[0]
