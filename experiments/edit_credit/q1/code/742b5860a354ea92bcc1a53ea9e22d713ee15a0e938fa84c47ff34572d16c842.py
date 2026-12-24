import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_clip_kernel(logits_ptr, targets_ptr, out_ptr, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    logits = tl.load(logits_ptr + offsets, mask=mask)
    targets = tl.load(targets_ptr + offsets, mask=mask)

    # stable BCE-with-logits: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    bce = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))

    partial = tl.sum(tl.where(mask, bce, 0.0))
    tl.atomic_add(out_ptr, partial)
    tl.atomic_add(out_ptr + 1, tl.sum(tl.where(mask, 1.0, 0.0)))


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        acc = torch.zeros(2, device=logits.device, dtype=logits.dtype)
        _bce_clip_kernel[grid](logits, targets, acc, n_elements, BLOCK_SIZE=BLOCK)
        mean = acc[0] / acc[1]
        return torch.clip(mean, min=0.0, max=1.0)


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
