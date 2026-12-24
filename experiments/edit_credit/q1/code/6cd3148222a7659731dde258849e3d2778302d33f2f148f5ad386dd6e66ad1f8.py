import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, Out, Indices, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    y = tl.math.erf(tl.load(X + row * N + cols))
    # iterative selection sort: each step find argmin of remaining
    # mask out already-selected by setting to +inf
    mask = tl.full((N,), 1, dtype=tl.int32)
    for i in range(N):
        # value with mask applied
        masked = tl.where(mask == 1, y, float('inf'))
        min_val = tl.min(masked)
        # argmin: first index where masked == min_val
        # eq is 1 where masked == min_val and not yet selected
        eq = ((masked == min_val) & (mask == 1)).to(tl.int32)
        # index of first eq: use cumsum trick
        # pos = sum of eq before this index; first has pos==0
        # idx = sum(cols * eq * (cumsum_eq == 1))  -- complex
        # simpler: idx = min of cols where eq==1
        idx = tl.min(tl.where(eq == 1, cols, N))
        tl.store(Out + row * N + i, min_val)
        tl.store(Indices + row * N + i, idx)
        # remove selected
        mask = tl.where(cols == idx, 0, mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        indices = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _erf_sort_kernel[grid](x, out, indices, N)
        return out, indices
