import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(
    X,
    OUT,
    ADD,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * N

    addend = tl.load(ADD)

    offs_j = tl.arange(0, BLOCK_N)
    mask_j = offs_j < N

    # rank-only copy padded with +inf so padded slots sort to the end
    xinf = tl.load(X + base + offs_j, mask=mask_j, other=float("inf"))
    # zero-padded copy for the multiply so 0 * sentinel never yields NaN
    x0 = tl.load(X + base + offs_j, mask=mask_j, other=0.0)

    # rank_j = #{k: x_k < x_j} + #{k<j: x_k == x_j}   (stable order statistic rank)
    xk = xinf[:, None]          # [k]
    xj = xinf[None, :]          # [j]
    kk = offs_j[:, None]
    jj = offs_j[None, :]
    lt = (xk < xj)
    eq_before = (xk == xj) & (kk < jj)
    m = (lt | eq_before).to(tl.int32)
    rank = tl.sum(m, axis=0)          # [j]

    # scatter: out[i] = x_j where rank_j == i
    match = (rank[None, :] == offs_j[:, None]).to(x0.dtype)   # [i, j]
    gathered = tl.sum(match * x0[None, :], axis=1)            # [i]
    gathered = gathered + addend

    tl.store(OUT + base + offs_j, gathered, mask=mask_j)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        N = self.vector_size
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        numel = x2.numel()
        n_rows = numel // N
        BLOCK_N = _next_pow2(N)
        grid = (n_rows,)
        _sort_gather_add_kernel[grid](
            x2, out, self.addend, N, BLOCK_N=BLOCK_N,
        )
        return out
