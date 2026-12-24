import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Y, scalar, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + offs, mask=mask, other=float('inf'))
    v = v + scalar

    # Selection sort ascending into a virtual array of size BLOCK_SIZE.
    for i in range(0, BLOCK_SIZE):
        imask = i < N
        min_idx = i
        for j in range(i + 1, BLOCK_SIZE):
            jmask = j < N
            jv = tl.where(jmask, v, float('inf'))
            cur_min = tl.min(v)
            if jv < cur_min:
                min_idx = j
        # swap v[i] and v[min_idx]
        vi = tl.where(tl.arange(0, BLOCK_SIZE) == i, v, 0.0)
        vmi = tl.where(tl.arange(0, BLOCK_SIZE) == min_idx, v, 0.0)
        vi = tl.max(vi)
        vmi = tl.max(vmi)
        v = tl.where(tl.arange(0, BLOCK_SIZE) == i, vmi, v)
        v = tl.where(tl.arange(0, BLOCK_SIZE) == min_idx, vi, v)

    tl.store(Y + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        if N < BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_sort_kernel[grid](x, out, self.scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
