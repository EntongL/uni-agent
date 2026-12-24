import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_sqrt_kernel(logits_ptr, targets_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # Each program reduces a chunk, then atomically accumulates the sum into out_ptr.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    chunk = tl.cdiv(numel, num_progs)
    start = pid * chunk
    end = tl.minimum(start + chunk, numel)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < end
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
        buf = torch.zeros(1, dtype=logits.dtype, device=logits.device)
        out = torch.empty(1, dtype=logits.dtype, device=logits.device)
        BLOCK = 1024
        grid = (256,)
        _bce_sqrt_kernel[grid](logits, targets, buf, numel, BLOCK=BLOCK)
        _finalize_kernel[(1,)](buf, out, numel)
        return out
