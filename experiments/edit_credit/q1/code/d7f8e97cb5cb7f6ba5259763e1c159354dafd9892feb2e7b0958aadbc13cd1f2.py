import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(
    x_ptr,
    addend_ptr,
    out_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * n
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    # Load vector x (single row of length n), masked.
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float("inf"))

    # Rank of each position i among all positions j: rank_i = sum_j [x_j < x_i]
    # + tie-break [j < i]. Mirrors torch.sort (stable) argsort rank.
    # val_i[0], val_j[1] broadcast: x_i[:,None] vs x_j[None,:]
    xi = vals[:, None]  # [n,1]
    xj = vals[None, :]  # [1,n]
    i_idx = offs[:, None]
    j_idx = offs[None, :]
    jmask = (offs < n)[None, :]
    imask = (offs < n)[:, None]

    less = xj < xi            # [n,n] : x_j < x_i
    tie_before = (j_idx < i_idx) & (xj == xi)
    valid_j = jmask & imask
    rank = tl.sum(tl.where(valid_j, less + tie_before, 0.0), axis=1)  # [n]

    rank = tl.where(offs < n, rank, 0)

    # torch.sort argsort gives rank positions; sorted_indices[i] = original index
    # whose value is the i-th smallest. We need inverse permutation.
    # rank[p] = number of elements strictly before position p in sorted order.
    # So sorted_indices[rank[p]] = p. Gather: result[rank[p]] = x[p].
    # Equivalent: out[k] = x[p] where rank[p]==k.
    # Build out via scatter: for each p, out[rank[p]] = x[p] + addend.
    # We instead compute out[k] directly: out[k] = value of p with rank[p]==k.
    # Since rank is a permutation of 0..n-1, out[k] = x[p] where rank[p]==k.
    # Compute by matching: out[k] = sum_p x[p] * (rank[p]==k). Use one-hot.
    rk = rank  # [n]
    # onehot[k,p] = (rank[p]==k)
    eq = (rk[None, :] == offs[:, None])  # [n(n rows=k), n cols=p]
    # restrict cols to valid p
    eq = tl.where(imask.T & (offs[None, :] < n)[None, :], eq, 0.0)
    # out[k] = sum_p x[p] * eq[k,p]
    xvals = tl.load(x_ptr + base + offs, mask=(offs < n), other=0.0)
    gathered = tl.sum(tl.where(eq, xvals[None, :], 0.0), axis=1)  # [n] k-indexed

    addend = tl.load(addend_ptr)
    result = gathered + addend

    ooffs = tl.arange(0, BLOCK_SIZE)
    tl.store(out_ptr + base + ooffs, result, mask=(ooffs < n))


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        n = x.shape[-1]
        x2d = x.reshape(-1, n)
        rows = x2d.shape[0]
        flat = x2d.reshape(-1)
        out = torch.empty_like(flat)

        BLOCK_SIZE = triton.next_power_of_2(n)
        addend_flat = self.addend.reshape(-1)

        # one program per row
        grid = (rows,)
        _sort_gather_add_kernel[grid](
            flat, addend_flat, out, n, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
