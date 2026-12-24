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

    # Load vector x for this row.
    xvals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)

    # rank[p] = number of positions q that sort strictly before p,
    # with stable tie-break q < p. Mirrors torch.sort stable argsort rank.
    # less[q,p] = x[q] < x[p]; tie_before[q,p] = (x[q]==x[p]) & (q<p)
    xp = xvals[None, :]   # [1,P] value at p
    xq = xvals[:, None]   # [Q,1] value at q
    p_idx = offs[None, :]
    q_idx = offs[:, None]
    less = xq < xp                       # [Q,P]
    tie_before = (xq == xp) & (q_idx < p_idx)
    qvalid = (offs < n)[:, None]
    pvalid = (offs < n)[None, :]
    valid = qvalid & pvalid
    rank = tl.sum(tl.where(valid, (less | tie_before).to(tl.int32), 0), axis=0)  # [P] = per p
    rank = tl.where(mask, rank, 0)

    # sorted_x[k] = value of p whose rank[p] == k  (k-th smallest)
    # eq[k,p] = (rank[p] == k) & mask[p]
    eq = (rank[None, :] == offs[:, None]) & pvalid  # [K,P]
    gathered = tl.sum(tl.where(eq, xvals[None, :], 0.0), axis=1)  # [K]

    addend = tl.load(addend_ptr)
    result = gathered + addend

    tl.store(out_ptr + base + offs, result, mask=mask)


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

        grid = (rows,)
        _sort_gather_add_kernel[grid](
            flat, addend_flat, out, n, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(x.shape)
