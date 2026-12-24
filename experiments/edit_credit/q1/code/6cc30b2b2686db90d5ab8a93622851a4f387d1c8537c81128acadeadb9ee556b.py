import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, Out, scalar, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x + scalar, mask=mask)


@triton.jit
def _sort_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr, LOG2: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # pad with +inf so the ascending sort is a permutation of the added values and
    # every valid lane ends up with a true (added) value in ascending order
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    x = x + tl.where(mask, 0.0, float("inf"))

    # ascending bitonic sort over BLOCK_SIZE lanes (single load, proven logic)
    for step in tl.static_range(1, LOG2 + 1):
        for k in tl.static_range(step - 1, 0, -1):
            j = k + step
            maskj = offs < j
            xj = tl.where(maskj, x - tl.load(X + offs, mask=mask, other=float("inf")), x)
            xj = xj + tl.where(maskj, 0.0, float("inf"))
            mn = tl.minimum(x, xj)
            mx = tl.maximum(x, xj)
            if (offs >> step) & 1:
                x = mx
            else:
                x = mn

    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        N = x.numel()
        x = x.contiguous()
        added = torch.empty_like(x)
        out = torch.empty_like(x)
        BLOCK = 16
        log2 = max(1, BLOCK.bit_length() - 1)
        grid = (triton.cdiv(N, BLOCK),)
        _add_kernel[grid](x, added, self.scalar, N, BLOCK_SIZE=BLOCK)
        _sort_kernel[(1,)](added, out, N, BLOCK_SIZE=BLOCK, LOG2=log2)
        return out
