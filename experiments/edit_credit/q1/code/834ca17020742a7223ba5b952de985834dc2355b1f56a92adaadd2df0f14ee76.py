import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(x_ptr, out_ptr, numel, scalar, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    vals = vals + scalar

    # For each output position k, compute the k-th smallest value.
    # kth_smallest = min over i of (vals[i] + BIG * (num_less_than_or_equal_exceeds_k))
    #
    # For each i, count how many elements are strictly less than vals[i]:
    #   nless[i] = sum_j (vals[j] < vals[i])
    # And how many elements equal vals[i] with index < i:
    #   neq_before[i] = sum_j (vals[j] == vals[i]) * (j < i)
    # rank[i] = nless[i] + neq_before[i]
    # result[k] = vals[i] where rank[i] == k
    #
    # To compute nless[i] for all i simultaneously in triton:
    # We need a (BLOCK, BLOCK) comparison. Let's use broadcasting.
    # a = vals reshaped to (BLOCK, 1)
    # b = vals reshaped to (1, BLOCK)
    # cmp = (b < a) gives (BLOCK, BLOCK) where cmp[i,j] = vals[j] < vals[i]

    a = tl.reshape(vals, (BLOCK, 1))
    b = tl.reshape(vals, (1, BLOCK))
    oa = tl.reshape(offs, (BLOCK, 1))
    ob = tl.reshape(offs, (1, BLOCK))

    # cmp[i, j] = 1 if vals[j] < vals[i]
    cmp_less = tl.where(b < a, 1, 0)
    # cmp_eq[i, j] = 1 if vals[j] == vals[i]
    cmp_eq = tl.where(b == a, 1, 0)
    # idx_before[i, j] = 1 if j < i
    idx_before = tl.where(ob < oa, 1, 0)

    # rank[i] = sum_j (cmp_less[i,j] + cmp_eq[i,j] * idx_before[i,j])
    # Sum over axis 1 (the j axis)
    rank = tl.sum(cmp_less + cmp_eq * idx_before, axis=1)
    # rank is now (BLOCK, 1) - reshape to (BLOCK,)
    rank = tl.reshape(rank, (BLOCK,))

    # result[k] = vals[i] where rank[i] == k
    # For each k, find the i where rank[i] == k and take vals[i]
    # match[k, i] = (rank[i] == k)
    rank_b = tl.reshape(rank, (1, BLOCK))
    k_b = tl.reshape(offs, (BLOCK, 1))
    match = tl.where(rank_b == k_b, vals, 0.0)
    # result[k] = sum_i match[k, i] (only one i matches for each k)
    result = tl.sum(match, axis=1)
    result = tl.reshape(result, (BLOCK,))

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        numel = x.numel()
        BLOCK = 1
        while BLOCK < numel:
            BLOCK *= 2
        out = torch.empty(numel, dtype=x.dtype, device=x.device)
        _add_sort_kernel[(1,)](x, out, numel, self.scalar, BLOCK=BLOCK)
        return out
