import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_nansum_kernel(X, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    vals = tl.load(X + row * N + offs)
    vals = tl.where(vals != vals, 0.0, vals)
    tl.store(OUT + row, tl.sum(vals))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        ns = self.new_shape
        # reshape to new_shape; unknown dim resolved from total element count
        n = x.numel()
        known = 1
        for s in ns:
            if s is not None and s != -1:
                known *= int(s)
        if known <= 0:
            known = 1
        dims = []
        for s in ns:
            if s is None or s == -1:
                dims.append(max(1, n // known))
            else:
                dims.append(int(s))
        R = dims[0]
        N = n // R if R else 0

        base = x.view(tuple(dims)).contiguous()
        out = torch.empty((R,), dtype=base.dtype, device=base.device)
        BLOCK = max(16, triton.next_power_of_2(N))
        _row_nansum_kernel[(R,)](base, out, N=N, BLOCK=BLOCK)
        return out
