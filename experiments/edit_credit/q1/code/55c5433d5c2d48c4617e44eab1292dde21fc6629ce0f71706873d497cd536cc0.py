import torch
import triton
import triton.language as tl


@triton.jit
def _add_select_sort_kernel(x_ptr, out_ptr, scalar, n, BLOCK_SIZE: tl.constexpr):
    # x_flat = x.reshape(-1) (row-major), n = x.numel(), both powers of 2.
    # Output position j holds the j-th smallest of (x + scalar):
    #   cand_j = min over i of (x_i + scalar) + j * (count_i(x_i + scalar <= cand_j))
    # The additive constant (scalar) cancels inside the comparison, so this is a
    # pure selection sort over the original values; +scalar is applied at the end.
    i = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + i)  # [BLOCK_SIZE]
    zero = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=x.dtype)

    # j-th smallest, for every j, as a [BLOCK_SIZE, BLOCK_SIZE] tensor.
    cand = zero
    for j in range(BLOCK_SIZE):
        cnt = tl.sum(tl.where(x[None, :] <= cand[:, None], 1, 0), axis=1)  # [BLOCK_SIZE]
        new_cand = x[None, :] + j * cnt[:, None]  # [BLOCK_SIZE, BLOCK_SIZE]
        cand = tl.where((tl.arange(0, BLOCK_SIZE) == j)[:, None], new_cand, cand)

    # take column j (the j-th smallest) for each row j -> [BLOCK_SIZE]
    sel = tl.sum(tl.where(tl.arange(0, BLOCK_SIZE)[None, :] == tl.arange(0, BLOCK_SIZE)[:, None],
                          cand, zero), axis=1)
    tl.store(out_ptr + i, sel + scalar)


def _next_pow2(v):
    p = 1
    while p < v:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = int(x.numel())
        x_flat = x.reshape(n)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(max(1, n))
        _add_select_sort_kernel[(1,)](x_flat, out, self.scalar, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
