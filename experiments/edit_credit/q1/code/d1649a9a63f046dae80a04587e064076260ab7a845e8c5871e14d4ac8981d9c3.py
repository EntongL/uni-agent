import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Load all elements (N <= BLOCK), add scalar already applied via X passed as x+scalar
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf'))
    # argsort: for each output position i, find the i-th smallest
    # Simple selection: for each rank, count how many elements are smaller
    # We compute sorted values via repeated min extraction
    # For small N this is fine. Use a rank-based approach:
    # sorted_val[i] = value whose rank == i
    # rank of element j = number of elements strictly less than element j
    #   + number of elements equal to element j with index < j
    # Simpler: bubble/selection sort in register for small BLOCK
    result = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    remaining = tl.load(X + offs, mask=mask, other=float('inf'))
    for i in tl.range(0, N):
        m = tl.min(remaining)
        # find index of min and set it to inf
        idx = tl.min(tl.where(remaining == m, offs, BLOCK))
        result = tl.where(offs == i, m, result)
        remaining = tl.where(offs == idx, float('inf'), remaining)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        out = torch.empty_like(x)
        # add scalar
        x_add = x + self.scalar
        n = x_add.numel()
        BLOCK = triton.next_power_of_2(n)
        _add_sort_kernel[(1,)](x_add, out, n, BLOCK=BLOCK)
        return out
