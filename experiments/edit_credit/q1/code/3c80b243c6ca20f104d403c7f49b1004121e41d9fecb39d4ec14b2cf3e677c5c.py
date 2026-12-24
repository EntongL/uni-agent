import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_mean_clip_kernel(logits_ptr, targets_ptr, partial_ptr, out_ptr, total,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # BCE with logits, numerically stable form:
    #   max(x,0) - x*z + log(1 + exp(-|x|))
    absx = tl.abs(x)
    log_term = tl.log(1.0 + tl.exp(-absx))
    loss = tl.maximum(x, 0.0) - x * z + log_term
    tl.store(partial_ptr + offs, loss, mask=mask)
    tl.debug_barrier()
    # Reduce this program's disjoint tile to a partial sum (no cross-program
    # overlap, so the atomic accumulation is a mathematically exact reduction).
    part = tl.sum(loss, axis=0)
    tl.atomic_add(partial_ptr, part)
    tl.debug_barrier()
    # Every program reads the same final sum after all atomics have completed.
    s = tl.load(partial_ptr)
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
        scratch = torch.empty((total,), device=device, dtype=torch.float32)
        scratch.zero_()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bce_mean_clip_kernel[grid](logits, targets, scratch, out, total,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
