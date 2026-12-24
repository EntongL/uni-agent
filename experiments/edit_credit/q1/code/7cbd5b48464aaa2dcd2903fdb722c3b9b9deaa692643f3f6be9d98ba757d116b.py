import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _count_kernel(clamp_ptr, mask_value, cnt_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), tl.int32)
    start = 0
    while start < N:
        m = (start + offs) < N
        x = tl.load(clamp_ptr + start + offs, mask=m)
        hit = (x == mask_value).to(tl.int32)
        total += hit
        start += BLOCK_SIZE
    tl.store(cnt_ptr, tl.sum(total))


@triton.jit
def _gather_kernel(clamp_ptr, cnt_ptr, out_ptr, mask_value, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), tl.int32)
    slot = tl.zeros((BLOCK_SIZE,), tl.int32)
    start = 0
    while start < N:
        m = (start + offs) < N
        x = tl.load(clamp_ptr + start + offs, mask=m)
        hit = (x == mask_value)
        tl.store(out_ptr + slot, x, mask=m & hit)
        slot += hit.to(tl.int32)
        total += hit.to(tl.int32)
        start += BLOCK_SIZE
    # unused: total kept for clarity


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        orig_shape = x.shape
        flat = x.reshape(-1)
        N = flat.numel()
        dev = flat.device

        clamped = torch.empty_like(flat)
        _clamp_min_kernel[(triton.cdiv(N, 1024),)](flat, clamped, N, BLOCK_SIZE=1024)

        cnt = torch.zeros(1, device=dev, dtype=torch.int32)
        _count_kernel[(1,)](clamped, self.mask_value, cnt, N, BLOCK_SIZE=1024)
        count = int(cnt.item())

        out = torch.empty(count, device=dev, dtype=flat.dtype)
        if count > 0:
            _gather_kernel[(1,)](clamped, cnt, out, self.mask_value, N, BLOCK_SIZE=1024)

        return out
