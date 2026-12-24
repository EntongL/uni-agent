import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_bce_kernel(logits_ptr, targets_ptr, x_ptr, loss_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    t = tl.load(targets_ptr + offs, mask=mask, other=0.0)

    # GELU (erf-based, matches F.gelu default)
    sqrt_half: tl.constexpr = 0.7071067811865476
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))

    # BCEWithLogitsLoss applied to gelu output: max(gelu,0) - gelu*t + log(1+exp(-|gelu|))
    abs_gelu = tl.abs(gelu)
    bce = tl.maximum(gelu, 0.0) - gelu * t + tl.log(1.0 + tl.exp(-abs_gelu))

    tl.store(x_ptr + offs, gelu, mask=mask)
    tl.store(loss_ptr + offs, bce, mask=mask)


@triton.jit
def _reduce_kernel(loss_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(loss_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = torch.empty_like(logits)
        loss_elem = torch.empty_like(logits)
        loss_out = torch.empty((), device=logits.device, dtype=logits.dtype)
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_bce_kernel[grid](logits, targets, x, loss_elem, n_elements, BLOCK=BLOCK)
        _reduce_kernel[grid](loss_elem, loss_out, n_elements, BLOCK=BLOCK)
        return loss_out / n_elements, x
