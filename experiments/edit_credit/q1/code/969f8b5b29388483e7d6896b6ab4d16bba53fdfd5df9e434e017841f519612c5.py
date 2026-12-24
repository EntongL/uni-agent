import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scan_block(
    x_ptr,
    out_ptr,
    base_ptr,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    c = tl.cumsum(sel, 0)
    b = tl.atomic_add(base_ptr + pid, c[-1], sem="acq_rel")
    tl.store(out_ptr + b + c - 1, x, mask=sel == 1)


@triton.jit
def _count_kernel(
    x_ptr,
    count_ptr,
    total,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < total
    x = tl.load(x_ptr + offs, mask=m, other=float("inf"))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    tl.store(count_ptr, tl.sum(sel, 0))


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
        BLOCK = 256
        nb = triton.cdiv(total, BLOCK)
        base = torch.zeros(nb, dtype=torch.int32, device=x.device)
        count = torch.zeros(1, dtype=torch.int32, device=x.device)
        _scan_block[(nb,)](x, out, base, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        _count_kernel[(1,)](x, count, total, self.min_value, self.mask_value, BLOCK_SIZE=256)
        n = int(count.item())
        return out[:n]
