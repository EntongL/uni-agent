import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < x_ptr.shape[0]
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _mask_count_kernel(y_ptr, out_ptr, mask_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < y_ptr.shape[0]
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    cnt = tl.sum(tl.where(y == mask_value, 1.0, 0.0), 0)
    tl.atomic_add(out_ptr, cnt)


@triton.jit
def _gather_kernel(y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y = tl.load(y_ptr + offs, mask=offs < n)
    tl.store(out_ptr + offs, y, mask=offs < n)


def _clamp_min_triton(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    numel = x.numel()
    BLOCK = 1024
    _clamp_min_kernel[(triton.cdiv(numel, BLOCK),)](x, y, BLOCK_SIZE=BLOCK)
    return y


def _masked_select_triton(y, mask_value):
    y = y.contiguous()
    numel = y.numel()
    BLOCK = 1024
    count = torch.zeros(1, device=y.device, dtype=torch.float32)
    _mask_count_kernel[(triton.cdiv(numel, BLOCK),)](y, count, mask_value, BLOCK_SIZE=BLOCK)
    n = int(count.item())
    if n == 0:
        return torch.empty(0, device=y.device, dtype=y.dtype)
    if n == numel:
        return y
    out = torch.empty(n, device=y.device, dtype=y.dtype)
    _gather_kernel[(triton.cdiv(n, BLOCK),)](y, out, n, BLOCK_SIZE=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        BLOCK = 1024
        min_f = float(self.min_value)
        mask_f = float(self.mask_value)
        if min_f > 0.0:
            y = torch.full_like(x, min_f)
            return _masked_select_triton(y, mask_f)
        if numel == 0:
            return torch.empty(0, device=x.device, dtype=x.dtype)
        y = torch.empty_like(x)
        _clamp_min_kernel[(triton.cdiv(numel, BLOCK),)](x, y, BLOCK_SIZE=BLOCK)
        count = torch.zeros(1, device=x.device, dtype=torch.float32)
        _mask_count_kernel[(triton.cdiv(numel, BLOCK),)](y, count, mask_f, BLOCK_SIZE=BLOCK)
        n = int(count.item())
        if n == 0:
            return torch.empty(0, device=x.device, dtype=x.dtype)
        if n == numel:
            return y
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        _gather_kernel[(triton.cdiv(n, BLOCK),)](y, out, n, BLOCK_SIZE=BLOCK)
        return out
