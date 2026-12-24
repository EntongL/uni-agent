import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_elem_kernel(logits_ptr, targets_ptr, loss_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Elementwise, numerically-stable BCE-with-logits over a fixed 256-program grid."""
    base = tl.program_id(0) * BLOCK_SIZE
    numel = tl.num_programs(0) * BLOCK_SIZE
    for start in range(base, numel, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # max(x,0) - x*z + log(1 + exp(-|x|))
        bce = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
        tl.store(loss_ptr + offs, bce, mask=mask)


@triton.jit
def _bce_reduce_kernel(loss_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Single-program reduction: mean over elements, then clip to [0, 1]."""
    base = tl.program_id(0) * BLOCK_SIZE
    numel = tl.num_programs(0) * BLOCK_SIZE
    total = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(base, numel, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.load(loss_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.where(mask, v, 0.0)
    s = tl.sum(total)
    mean = s / tl.cast(n_elements, tl.float32)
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
        loss_elem = torch.empty((n_elements,), device=logits.device, dtype=torch.float32)
        out = torch.empty((), device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE = 1024
        num_programs = 256
        _bce_elem_kernel[(num_programs,)](logits, targets, loss_elem, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        _bce_reduce_kernel[(1,)](loss_elem, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    logits = torch.randn(128, 10)
    targets = torch.empty(128, 10).random_(2)
    return [logits, targets]


def get_init_inputs():
    return []
