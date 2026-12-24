import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_sqrt_kernel(logits_ptr, targets_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # Grid-stride reduction: each program strides over the whole tensor.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
        z = tl.load(targets_ptr + offs, mask=mask, other=0.0)
        loss = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
        acc += tl.where(mask, loss, 0.0)
    total = tl.sum(acc)
    tl.atomic_add(out_ptr, total)


@triton.jit
def _finalize_kernel(sum_ptr, out_ptr, numel):
    total = tl.load(sum_ptr)
    mean_loss = total / numel
    tl.store(out_ptr, tl.sqrt(mean_loss))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        numel = logits.numel()
        out = torch.empty(1, dtype=logits.dtype, device=logits.device)
        out.zero_()
        BLOCK = 1024
        _bce_sqrt_kernel[(256,)](logits, targets, out, numel, BLOCK=BLOCK)
        _finalize_kernel[(1,)](out, out, numel)
        return out
