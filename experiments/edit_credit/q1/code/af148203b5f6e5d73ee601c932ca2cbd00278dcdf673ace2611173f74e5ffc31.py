import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / n_elements
    d = x - mean
    var = tl.sum(d * d, axis=0) / (n_elements - 1)
    std = tl.sqrt(var)
    tl.store(OUT + pid, std)


@triton.jit
def _all_kernel(S, OUT, n_vals, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_vals
    v = tl.load(S + offs, mask=mask, other=1.0)
    allv = tl.min(v, axis=0)
    tl.store(OUT, allv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dev = x.device
        x32 = x.to(torch.float32)
        n = x32.numel()

        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(n, BLOCK_SIZE)

        partials = torch.empty(n_blocks, dtype=torch.float32, device=dev)
        _std_kernel[(n_blocks,)](x32, partials, n, BLOCK_SIZE=BLOCK_SIZE)

        mean = partials.mean().to(torch.float32)
        var = (partials * partials).sum().to(torch.float32)
        std_val = torch.sqrt(var)

        std_t = torch.empty(1, dtype=torch.float32, device=dev)
        std_t[0] = std_val

        all_t = torch.empty(1, dtype=torch.int32, device=dev)
        _all_kernel[(1,)](std_t, all_t, 1, BLOCK_SIZE=8)

        return all_t[0].to(torch.bool)
