import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_count_kernel(X, Count, min_value, mask_value, N,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.maximum(x, min_value)
    flag = (c == mask_value).to(tl.int32)
    tl.atomic_add(Count, tl.sum(flag, 0))


@triton.jit
def _clamp_select_kernel(X, Out, min_value, mask_value, N,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.maximum(x, min_value)
    flag = (c == mask_value).to(tl.int32)
    excl = tl.cumsum(flag, 0) - flag
    tl.store(Out + excl, c, mask=mask & (flag == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        mv = self.min_value
        kv = self.mask_value
        n = x.numel()
        dev = x.device
        bs = 128
        grid = (triton.cdiv(n, bs),)
        cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
        _clamp_count_kernel[grid](x, cnt, mv, kv, n, BLOCK_SIZE=bs)
        k = int(cnt.item())
        out = torch.empty((k,), device=dev, dtype=x.dtype)
        _clamp_select_kernel[grid](x, out, mv, kv, n, BLOCK_SIZE=bs)
        return out
