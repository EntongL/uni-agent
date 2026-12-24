import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_reduce_kernel(logits_ptr, targets_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = 0
    while base < total:
        mask = (base + offs) < total
        x = tl.load(logits_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(targets_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        absx = tl.abs(x)
        log_term = tl.log(1.0 + tl.exp(-absx))
        loss = tl.maximum(x, 0.0) - x * z + log_term
        acc += loss
        base += BLOCK_SIZE
    s = tl.sum(acc)
    mean = s / total
    clipped = tl.maximum(mean, 0.0)
    clipped = tl.minimum(clipped, 1.0)
    tl.store(out_ptr, clipped)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.contiguous()
        targets = targets.contiguous()
        total = logits.numel()
        device = logits.device
        out = torch.empty((), device=device, dtype=logits.dtype)
        BLOCK_SIZE = 256
        _bce_reduce_kernel[(1,)](logits, targets, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
