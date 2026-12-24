import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Sort N elements along the last dimension for each row
    # X is 2D: [rows, N], Out is 2D: [rows, N]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + row * N + offs, mask=mask, other=float('inf'))
    # Selection sort in register
    result = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    remaining = vals
    for i in tl.range(0, N):
        m = tl.min(remaining)
        idx = tl.min(tl.where(remaining == m, offs, BLOCK))
        result = tl.where(offs == i, m, result)
        remaining = tl.where(offs == idx, float('inf'), remaining)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        x_add = x + self.scalar
        rows = x_add.shape[0]
        n = x_add.shape[-1]
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(rows,)](x_add, out, n, BLOCK=BLOCK)
        return out
