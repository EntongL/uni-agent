import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_mask_count_kernel(X, Count, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xc = tl.maximum(x, min_value)
    hit = (xc == mask_value).to(tl.int32)
    tl.atomic_add(Count, tl.sum(hit, 0))


@triton.jit
def _clamp_mask_store_kernel(X, Out, Pos, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    hit = sel.to(tl.int32)
    rel = tl.cumsum(hit, 0) - 1
    ksum = tl.sum(hit, 0)
    base = tl.atomic_add(Pos, ksum, sem="acq_rel")
    slot = base - ksum + rel
    tl.store(Out + slot, xc, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        count = torch.zeros(1, dtype=torch.int32, device=dev)
        _clamp_mask_count_kernel[grid](x, count, self.min_value, self.mask_value, N, BLOCK_SIZE=BLOCK_SIZE)
        cnt = int(count.item())

        if cnt == 0:
            return torch.empty((0,), dtype=x.dtype, device=dev)

        out = torch.empty((cnt,), dtype=x.dtype, device=dev)
        pos = torch.zeros(1, dtype=torch.int32, device=dev)
        _clamp_mask_store_kernel[grid](x, out, pos, self.min_value, self.mask_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
