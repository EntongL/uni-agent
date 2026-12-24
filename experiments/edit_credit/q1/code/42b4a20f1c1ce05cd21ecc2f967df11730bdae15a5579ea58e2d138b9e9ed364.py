import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_kernel(logits_ptr, targets_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    logits = tl.load(logits_ptr + offsets, mask=mask)
    targets = tl.load(targets_ptr + offsets, mask=mask)

    # stable BCE-with-logits: max(x,0) - x*z + log(1 + exp(-|x|))
    abs_x = tl.abs(logits)
    bce = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-abs_x))
    tl.store(out_ptr + offsets, bce, mask=mask)


@triton.jit
def _bce_reduce_kernel(loss_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total = 0.0
    for start in range(0, n_elements, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        vals = tl.load(loss_ptr + offsets, mask=mask)
        acc = tl.where(mask, vals, 0.0)
        total += tl.sum(acc)
    n = tl.cast(n_elements, tl.float32)
    mean = total / n
    mean = tl.maximum(mean, 0.0)
    mean = tl.minimum(mean, 1.0)
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        n_elements = logits.numel()
        loss_elem = torch.empty_like(logits)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _bce_with_logits_loss_kernel[grid](logits, targets, loss_elem, n_elements, BLOCK_SIZE=BLOCK)
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        _bce_reduce_kernel[(1,)](loss_elem, out, n_elements, BLOCK_SIZE=1024)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
