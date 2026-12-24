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
    # GELU (erf form)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    tl.store(x_ptr + offs, gelu, mask=mask)
    t = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    # BCEWithLogitsLoss: max(x,0) - x*t + log(1+exp(-|x|)), mean reduction
    bce = tl.maximum(gelu, 0.0) - gelu * t + tl.math.log1p(tl.exp(-tl.abs(gelu)))
    total = tl.sum(tl.where(mask, bce, 0.0))
    tl.atomic_add(loss_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = torch.empty_like(logits)
        loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_bce_kernel[grid](logits, targets, x, loss, n_elements, BLOCK=BLOCK)
        loss = loss / n_elements
        return loss, x
