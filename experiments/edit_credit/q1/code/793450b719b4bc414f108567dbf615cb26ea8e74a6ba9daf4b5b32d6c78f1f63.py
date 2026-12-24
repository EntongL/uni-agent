import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, OUT, N, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    x = x + scalar

    i = tl.arange(0, BLOCK)
    j = tl.arange(0, BLOCK)

    # 2-D mask (BLOCK, BLOCK): rows = element i, cols = element j.
    # A column is "below i" when x[j] < x[i], or (tie) x[j] == x[i] and j < i.
    # mask_j hides out-of-range columns so they never count.
    below = (x[None, :] < x[:, None]) | ((x[None, :] == x[:, None]) & (j[None, :] < i[:, None]))
    below = below & mask[None, :]

    # rank[i] = number of columns below i (tl.max over axis=1 -> (BLOCK,)).
    rank = tl.max(below.to(x.dtype), axis=1)

    out_idx = pid * BLOCK + rank
    tl.debug_barrier()
    tl.store(OUT + out_idx, x, mask=out_idx < N)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n > 0:
            BLOCK = max(16, triton.next_power_of_2(n))
            if BLOCK > 4096:
                BLOCK = 4096
            grid = (triton.cdiv(n, BLOCK),)
            _add_sort_kernel[grid](x, out, n, self.scalar, BLOCK=BLOCK)
        return out
