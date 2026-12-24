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
# predicate is cast to an explicit fp32 0/1 mask BEFORE tl.sum, and rank arithmetic
# is carried in fp32 then re-bounded to a clean integer identity test.
@triton.jit
def _row_ascending_sort_kernel(
    x_ptr,
    out_ptr,
    M, N,
    N_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)

    base = x_ptr + row * N
    offs = tl.arange(0, N_BLOCK)
    mask = offs < N
    fm = mask.to(tl.float32)                      # [N] fp30 0/1

    # x_k : value of element k in this row  -> shape [N_BLOCK] (fp32)
    x_k = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # Pairwise value matrices over (m, i).
    X_m = x_k[:, None]                            # [m, 1] broadcast to [m, i]
    X_i = x_k[None, :]                            # [1, i] broadcast to [m, i]

    # validity masks broadcast to [m, i]
    vm = fm[:, None]                              # m valid
    vi = fm[None, :]                              # i valid
    vmi = vm * vi                                 # both valid

    # less(m,i) = x_m < x_i, counted only over valid m and valid i
    less_f = tl.where(X_m < X_i, 1.0, 0.0) * vmi  # [m, i] fp32
    # equal & before(m<i): use index compare; guard validity
    mi = offs[:, None].to(tl.float32)             # m index
    ii = offs[None, :].to(tl.float32)             # i index
    eq_f = tl.where(X_m == X_i, 1.0, 0.0) * vmi   # [m, i] fp32
    before_f = tl.where(mi < ii, 1.0, 0.0) * vmi  # [m, i] fp32

    # rank[i] = sum_m less(m,i) + sum_m (eq & before)(m,i)   -> fp32 [i]
    less_i = tl.sum(less_f, 0)                    # [i] fp32
    eqb_i = tl.sum(eq_f * before_f, 0)            # [i] fp32
    rank_i = less_i + eqb_i                       # [i] fp32, integer-valued

    # scatter: out_j = sum_i x_i * (rank_i == j), j valid
    # rank_eq[j,i] = (rank_i == j) ; build via |rank_i - j| == 0 in fp32
    rj = tl.where((rank_i[None, :] - offs[:, None].to(tl.float32)) == 0.0, 1.0, 0.0)  # [j, i]
    rj = rj * vm[None, :] * vi[:, None]           # j valid (rows) & i valid (cols)
    contrib = rj * x_k[None, :]                   # [j, i] fp32
    out_j = tl.sum(contrib, 1)                    # [j] fp32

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
