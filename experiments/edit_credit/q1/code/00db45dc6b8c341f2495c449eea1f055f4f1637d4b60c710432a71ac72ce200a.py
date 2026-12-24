import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(
    x_ptr,
    count_ptr,
    total,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    # One program over the whole (small) tensor: clamp_min, then count the
    # elements that equal mask_value.  Writes the masked_select length.
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < total
    x = tl.load(x_ptr + offs, mask=m, other=float("inf"))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    tl.store(count_ptr, tl.sum(sel, 0))


@triton.jit
def _gather_kernel(
    x_ptr,
    out_ptr,
    base_ptr,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    # Standard stream compaction.  Each program independently runs an
    # inclusive scan over its block and claims a contiguous range in the
    # output via a single atomic_add of its block count.  The scan is
    # intra-program (exact on any backend); no program reads another's
    # base, so the result is deterministic.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    c = tl.cumsum(sel, 0)
    cnt = tl.sum(sel, 0)
    b = tl.atomic_add(base_ptr + pid, cnt, sem="acq_rel")
    tl.store(out_ptr + b + c - 1, x, mask=sel == 1)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total = x.numel()
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty_like(x)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)
        _count_kernel[(1,)](
            x, count, total, self.min_value, self.mask_value, BLOCK_SIZE=1024
        )
        n = int(count.item())
        if n == 0:
            return out[:0]
        BLOCK = 128
        nb = triton.cdiv(total, BLOCK)
        base = torch.zeros(nb, dtype=torch.int32, device=x.device)
        _gather_kernel[(nb,)](
            x, out, base, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK
        )
        return out[:n]
