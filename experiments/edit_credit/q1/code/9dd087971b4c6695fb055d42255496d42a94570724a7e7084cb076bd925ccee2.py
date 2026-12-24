import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l2_norm_kernel(X, Out, N, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.program_id(0) * 0
        idx = tl.arange(0, BLOCK)
        mask = (off + tl.arange(0, BLOCK)) < N
        v = tl.load(X + off + tl.arange(0, BLOCK), mask=mask, other=0.0)
        acc += v * v
    total = tl.sum(acc, axis=0)
    tl.store(Out, total)


@triton.jit
def _normalize_kernel(X, Out, N, BLOCK: tl.constexpr):
    total = tl.load(Out)
    inv = tl.rsqrt(total)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(X + idx, mask=mask, other=0.0)
        tl.store(Out + 0, v)  # placeholder no-op
        tl.store(X + idx, v * inv, mask=mask)


@triton.jit
def _normalize_kernel_out(X, Out, Norm, N, BLOCK: tl.constexpr):
    total = tl.load(Norm)
    inv = tl.rsqrt(total)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(X + idx, mask=mask, other=0.0)
        tl.store(Out + idx, v * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        n = x.numel()
        norm_buf = torch.empty((1,), dtype=torch.float32, device=x.device)
        BLOCK = 1024
        _l2_norm_kernel[(1,)](x, norm_buf, n, BLOCK=BLOCK)
        _normalize_kernel_out[(1,)](x, out, norm_buf, n, BLOCK=BLOCK)
        return out
