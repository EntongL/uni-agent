import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(
    x_ptr,
    out_ptr,
    addend_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Single program handles the whole 1-D vector of size N (small, e.g. 10).
    # BLOCK_SIZE is a power-of-2 >= N. Out-of-range lanes load +inf so they sort
    # to the end and never affect valid ranks; their stores are masked off.
    # Ascending-sorted values of x plus addend, via rank/scatter with a
    # lexicographic (value, index) tie-break so valid ranks are a unique perm.
    offs = tl.arange(0, BLOCK_SIZE)            # (B,)
    valid = offs < N
    INF: tl.constexpr = float("inf")
    vals = tl.load(x_ptr + offs, mask=valid, other=INF)   # (B,)
    addend = tl.load(addend_ptr)

    v_row = vals[:, None]                      # (B,1) value of element k
    v_col = vals[None, :]                      # (1,B) value of element j
    k_idx = offs[:, None]                      # (B,1) index of element k
    j_idx = offs[None, :]                      # (1,B) index of element j
    j_valid = (offs[None, :] < N)              # (1,B)

    less = v_col < v_row                       # vals[j] < vals[k]
    eq_and_jless = (v_col == v_row) & (j_idx < k_idx)
    contrib = ((less | eq_and_jless) & j_valid).to(tl.int32)
    rank = tl.sum(contrib, axis=1)             # (B,)

    res = vals + addend
    store_mask = valid & (rank < N)            # valid k -> unique rank in 0..N-1
    tl.store(out_ptr + rank, res, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _sort_gather_add_kernel[(1,)](
            x, out, self.addend, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
