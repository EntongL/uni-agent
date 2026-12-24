import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _kl_partial_kernel(logit_ptr, target_ptr, part_ptr, N, BLOCK: tl.constexpr):
    # per-element KLDivLoss term: target * (log(target) - logit)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    l = tl.load(logit_ptr + offs, mask=mask, other=0.0)
    # guard log(0): where t==0 the term t*log(t) is 0, so log value is irrelevant
    safe_t = tl.where(t > 0, t, 1.0)
    term = t * (tl.log(safe_t) - l)
    tl.store(part_ptr + pid, tl.sum(term))


@triton.jit
def _kl_reduce_kernel(part_ptr, out_ptr, NUM_PARTS, inv_batch, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM_PARTS
    vals = tl.load(part_ptr + offs, mask=mask, other=0.0)
    # batchmean: divide the summed terms by the batch size
    tl.store(out_ptr, tl.sum(vals) * inv_batch)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        batch_size, num_classes = x.shape
        N = batch_size * num_classes

        BLOCK = 64
        num_programs = (N + BLOCK - 1) // BLOCK
        inv_batch = 1.0 / batch_size

        silu_out = torch.empty_like(x)
        _silu_kernel[(num_programs,)](x, silu_out, N, BLOCK=BLOCK)

        parts = torch.empty(num_programs, device=x.device, dtype=x.dtype)
        _kl_partial_kernel[(num_programs,)](silu_out, target, parts, N, BLOCK=BLOCK)

        loss = torch.empty((), device=x.device, dtype=x.dtype)
        _kl_reduce_kernel[(1,)](parts, loss, num_programs, inv_batch, BLOCK=128)

        return loss
