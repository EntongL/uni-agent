import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_elementwise_kernel(logits_ptr, targets_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(logits_ptr + offs, mask=mask)
    z = tl.load(targets_ptr + offs, mask=mask)
    x = x.to(tl.float32)
    z = z.to(tl.float32)
    # BCE with logits, numerically stable form:
    # max(x,0) - x*z + log(1 + exp(-|x|))
    absx = tl.abs(x)
    log_term = tl.log(1.0 + tl.exp(-absx))
    loss = tl.maximum(x, 0.0) - x * z + log_term
    tl.store(out_ptr + offs, loss, mask=mask)


@triton.jit
def _mean_clip_kernel(loss_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = 0
    while base < total:
        mask = (base + offs) < total
        v = tl.load(loss_ptr + base + offs, mask=mask)
        acc += v
        base += BLOCK_SIZE
    s = tl.sum(acc)
    mean = s / total
    clipped = tl.maximum(mean, 0.0)
    clipped = tl.minimum(clipped, 1.0)
    out_ptr = out_ptr.to(tl.pointer_type(tl.float32))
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
        scratch = torch.empty((total,), device=device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bce_elementwise_kernel[grid](logits, targets, scratch, total, BLOCK_SIZE=BLOCK_SIZE)
        _mean_clip_kernel[(1,)](scratch, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
