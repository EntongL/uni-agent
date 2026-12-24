import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    work = vals
    for i in range(N):
        cur_min = tl.min(work)
        result = tl.where(idx == i, cur_min, result)
        is_min = (work == cur_min)
        min_idx_val = tl.min(tl.where(is_min, idx, BLOCK))
        work = tl.where(idx == min_idx_val, float('inf'), work)
    tl.store(Out + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
