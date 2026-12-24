import torch
import torch.nn as nn
import triton.language as tl


@tl.constexpr_function
def _npow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


@tl.jit
def _topk_nansum_kernel(x_ptr, out_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < BLOCK
    base = x_ptr + row * BLOCK
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    valid = tl.isfinite(x)

    # Top-K largest among finite values. NaNs are treated as -inf (excluded),
    # matching torch.topk which sorts NaNs to the end and drops them.
    for _ in tl.static_range(K):
        sel = tl.where(valid, x, float("-inf"))
        m = tl.max(sel)
        idx = tl.argmax(sel, 0)
        x = tl.where(offs == idx, float("-inf"), x)
        tl.atomic_add(out_ptr + row, m)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        total = x.shape[1] * x.shape[2]
        BLOCK = _npow2(total)
        out = torch.zeros(N, device=x.device, dtype=x.dtype)
        _topk_nansum_kernel[(N,)](x, out, self.k, BLOCK=BLOCK)
        return out
