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

    # In-register argsort (selection) of the tile, ascending.
    remaining = x
    pos = offs
    for _ in range(0, BLOCK):
        min_val = tl.min(remaining, axis=0)
        # position (original offset) of the first minimal element
        is_min = remaining == min_val
        min_pos = tl.sum(tl.where(is_min, pos, 0), axis=0)
        tl.store(OUT + pid * BLOCK + tl.arange(0, BLOCK), min_val)
        remaining = tl.where(is_min, float("inf"), remaining)
        pos = tl.where(is_min, N, pos)

    tl.debug_barrier()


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
