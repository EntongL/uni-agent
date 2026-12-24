import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    # First pass: find the row max.
    rmax = float('-inf')
    for off in tl.range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=float('-inf'))
        rmax = tl.maximum(rmax, tl.max(x, 0))

    # Second pass: sum of exp(x - rmax).
    lse = rmax
    if tl.isinf(rmax):
        # If max is +/-inf, logsumexp is that inf itself (or -inf when all -inf).
        lse = rmax
    else:
        s = 0.0
        for off in tl.range(0, N, BLOCK_SIZE):
            idx = off + tl.arange(0, BLOCK_SIZE)
            mask = idx < N
            x = tl.load(base + idx, mask=mask, other=float('-inf'))
            s += tl.sum(tl.exp(x - rmax), 0)
        lse = rmax + tl.log(s)

    is_inf = tl.isinf(lse)
    tl.store(OUT + row, is_inf)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N = x.shape
        out = torch.empty(B, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = min(triton.next_power_of_2(N), 1024)
        _logsumexp_isinf_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
