import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, scalar, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    x = x + scalar
    consumed = tl.zeros([BLOCK], dtype=tl.int1)
    for i in range(0, N):
        # candidate values: not yet consumed
        cand = tl.where(consumed, float('inf'), x)
        m = tl.min(cand, 0)
        # first index achieving the min among not-consumed
        is_min = (cand == m) & (~consumed)
        # pick smallest offs among is_min
        first_idx = tl.min(tl.where(is_min, offs, BLOCK), 0)
        tl.store(out_ptr + i, m)
        consumed = tl.where(offs == first_idx, True, consumed)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _add_sort_kernel[(1,)](x, out, self.scalar, N, BLOCK=BLOCK)
        return out
