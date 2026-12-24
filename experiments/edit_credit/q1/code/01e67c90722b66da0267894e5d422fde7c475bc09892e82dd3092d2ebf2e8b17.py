import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_masked_select_kernel(X, OUT, CNT, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    xv = tl.load(X + offs, mask=m, other=0.0)
    yv = tl.maximum(xv, min_value)
    hit = (yv == mask_value) & m
    cnt = tl.sum(hit.to(tl.int32))
    if cnt > 0:
        base = tl.atomic_add(CNT, cnt)
        pos = tl.cumsum(hit.to(tl.int32)) - 1
        tl.store(OUT + base + pos, yv, mask=hit)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 256
        if N == 0:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        cnt = torch.zeros((1,), dtype=torch.int32, device=x.device)
        _clamp_masked_select_kernel[grid](
            x, out, cnt, self.min_value, self.mask_value, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        c = cnt.item()
        if c == 0:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        return out[:c]
