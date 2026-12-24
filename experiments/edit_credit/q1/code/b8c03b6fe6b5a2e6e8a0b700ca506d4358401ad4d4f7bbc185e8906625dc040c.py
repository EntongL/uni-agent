import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_max_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + pid * BLOCK_SIZE + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    tl.atomic_max(out_ptr, m)


@triton.jit
def _global_denom_kernel(x_ptr, denom_ptr, gmax, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + pid * BLOCK_SIZE + offs, mask=mask, other=float("-inf"))
    e = tl.exp(x - gmax)
    s = tl.sum(e, axis=0)
    tl.atomic_add(denom_ptr, s)


@triton.jit
def _cos_softmax_kernel(x_ptr, out_ptr, gmax, denom, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + pid * BLOCK_SIZE + offs, mask=mask, other=float("-inf"))
    e = tl.exp(x - gmax)
    sm = e / denom
    tl.store(out_ptr + pid * BLOCK_SIZE + offs, tl.cos(sm), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            b, h, w = x.shape
            x2 = x.reshape(b * h, w)
        elif x.dim() == 2:
            x2 = x
        else:
            return torch.cos(torch.softmax(x, dim=self.dim))

        n = x2.numel()
        out2 = torch.empty_like(x2)
        neg = torch.full((1,), float("-inf"), device=x.device)
        pos = torch.zeros((1,), device=x.device)
        BLOCK_SIZE = 1024
        npg = triton.cdiv(n, BLOCK_SIZE)
        _global_max_kernel[(npg,)](x2, neg, n, BLOCK_SIZE=BLOCK_SIZE)
        gmax = neg.item()
        _global_denom_kernel[(npg,)](x2, pos, gmax, n, BLOCK_SIZE=BLOCK_SIZE)
        denom = pos.item()
        _cos_softmax_kernel[(npg,)](x2, out2, gmax, denom, n, BLOCK_SIZE=BLOCK_SIZE)
        out = out2.view_as(x) if x.dim() == 3 else out2
        return out
