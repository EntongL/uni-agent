import torch
import triton
import triton.language as tl


# Reference operator (dim == 1, 2-D input [M, N]):
#   sorted_indices = torch.argsort(x, dim=1)
#   gathered       = torch.gather(x, dim=1, index=sorted_indices)
# gather(x, 1, argsort(x,1)) == each row sorted in ascending order (the multiset
# of row values reordered ascending; tie order is irrelevant because equal values
# map to equal gathered values). We therefore emit, for every row, the ascending
# sort of that row's values, computed with a rank-based scatter fully in Triton.
#
# Backend note (Ascend/BiSheng HIR): boolean reductions feed vadd poorly, so every
# predicate is cast to an explicit fp32 0/1 mask BEFORE tl.sum.
@triton.jit
def _row_ascending_sort_kernel(
    x_ptr,
    out_ptr,
    M, N,
    N_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)

    base = x_ptr + row * N
    offs = tl.arange(0, N_BLOCK)                       # [K]
    mask = offs < N                                    # [K] bool
    fmk = mask.to(tl.float32)                          # [K] fp32 0/1

    # single-axis fp32 masks, pre-shaped once (NO re-indexing of shaped tensors)
    m_row = fmk[:, None]                               # [K,1]  -> "m"/"j" axis
    m_col = fmk[None, :]                               # [1,K]  -> "i" axis

    x_k = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)   # [K]

    X_m = x_k[:, None]                                 # [K,1] -> [m,i]
    X_i = x_k[None, :]                                 # [1,K] -> [m,i]

    mi = offs[:, None].to(tl.float32)                  # [K,1] m index
    ii = offs[None, :].to(tl.float32)                  # [1,K] i index

    vmi = m_row * m_col                                # [K,K] both valid

    less_f = tl.where(X_m < X_i, 1.0, 0.0) * vmi       # [m,i]
    eq_f = tl.where(X_m == X_i, 1.0, 0.0) * vmi        # [m,i]
    before_f = tl.where(mi < ii, 1.0, 0.0) * vmi       # [m,i]

    less_i = tl.sum(less_f, 0)                         # [i] fp32
    eqb_i = tl.sum(eq_f * before_f, 0)                 # [i] fp32
    rank_i = less_i + eqb_i                            # [i] fp32 integer-valued

    # rank_eq[j,i] = (rank_i == j);  axis0 = j (offs[:,None]), axis1 = i (rank[None,:])
    diff = rank_i[None, :] - offs[:, None].to(tl.float32)      # [j,i]
    rj = tl.where(diff == 0.0, 1.0, 0.0)                          # [j,i]
    rj = rj * m_row * m_col                        # j-valid(axis0) * i-valid(axis1)
    contrib = rj * x_k[None, :]                    # [j,i]
    out_j = tl.sum(contrib, 1)                     # [j] fp32

    obase = out_ptr + row * N
    tl.store(obase + offs, out_j, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        # Match reference parameter surface exactly (weight is unused by the
        # pure argsort+gather operator) so device/param plumbing lines up.
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 2:
            M, N = x.shape
        else:
            N = x.shape[-1]
            M = x.numel() // N
        N_BLOCK = triton.next_power_of_2(max(int(N), 1))
        _row_ascending_sort_kernel[(M,)](
            x, out, M, N, N_BLOCK=N_BLOCK
        )
        return out
