import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    vals = tl.math.erf(vals)
    # rank-based sort: for each element, count how many elements are smaller,
    # plus count ties with smaller index to break ties stably.
    # rank[i] = sum_j (vals[j] < vals[i]) + sum_j (vals[j] == vals[i] and j < i)
    # This gives a unique rank in [0, N) for each i.
    # Then sorted_vals[rank[i]] = vals[i], sorted_idx[rank[i]] = i.
    # Compute ranks via outer comparison.
    # vals is (BLOCK,). We need for each i: count of j where vals[j] < vals[i].
    # Use broadcasting: diff = vals[None, :] < vals[:, None]  -> (BLOCK, BLOCK)
    # less[i, j] = 1 if vals[j] < vals[i]
    less = (vals[None, :] < vals[:, None]).to(tl.int32)
    # equal tie-break: eq[i,j] = 1 if vals[j] == vals[i] and j < i
    eq = ((vals[None, :] == vals[:, None]) & (cols[None, :] < cols[:, None])).to(tl.int32)
    ranks = tl.sum(less, axis=1) + tl.sum(eq, axis=1)
    # Now scatter: out[ranks[i]] = vals[i], idx[ranks[i]] = i
    # Use where-based scatter into output arrays.
    # For each position p in [0,BLOCK): find i such that ranks[i] == p
    # Equivalent: out[p] = vals[i] where ranks[i]==p
    # Build output by gathering: for each p, the value is vals at the i where ranks[i]==p.
    # We can do: one_hot = (ranks[None, :] == cols[:, None])  # (BLOCK, BLOCK), one_hot[p,i]=1 if ranks[i]==p
    one_hot = (ranks[None, :] == cols[:, None]).to(tl.float32)
    sorted_vals = tl.sum(one_hot * vals[None, :], axis=1)
    sorted_idx = tl.sum(one_hot * cols[None, :].to(tl.float32), axis=1).to(tl.int32)
    tl.store(out_ptr + row * N + cols, sorted_vals, mask=mask)
    tl.store(idx_ptr + row * N + cols, sorted_idx, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((rows, N), device=x.device, dtype=torch.int32)
        _erf_sort_kernel[(rows,)](x, out, idx, N, BLOCK=N)
        return out, idx
