import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(x_ptr, addend_ptr, out_ptr, M, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_M)
    vmask = offs < M

    # a_inf used for rank/less/eq computation; out-of-range -> +inf so it sorts last
    a_inf = tl.load(x_ptr + base + offs, mask=vmask, other=float("inf"))
    # a_zero used for value reconstruction; out-of-range -> 0 to avoid inf*0 = nan
    a_zero = tl.load(x_ptr + base + offs, mask=vmask, other=0.0)
    addend = tl.load(addend_ptr)

    # broadcast to (j, k) matrix: row index j, col index k
    a_j = a_inf[:, None]      # [j,k] = a[j]
    a_k = a_inf[None, :]      # [j,k] = a[k]
    row_idx = offs[:, None]   # [j,k] = j
    col_idx = offs[None, :]   # [j,k] = k

    less = (a_k < a_j)                       # a_k < a_j
    eq = (a_k == a_j)                        # a_k == a_j
    k_lt_j = (col_idx < row_idx)             # k < j
    contrib = less.to(tl.float32) + (eq & k_lt_j).to(tl.float32)

    # stable rank of element j = number of k that sort before j
    rank = tl.sum(contrib, 1)               # shape (BLOCK_M,)  -> rank[j]

    # sorted_value[i] = a_zero[j] where rank[j] == i
    rank_j = rank[:, None]                   # [j,i] = rank[j]
    i_idx = offs[None, :]                    # [j,i] = i
    match = (rank_j == i_idx) & (vmask[:, None])
    sorted_val = tl.sum(a_zero[:, None] * match.to(tl.float32), 0)  # shape (BLOCK_M,) -> sorted_val[i]

    result = sorted_val + addend
    tl.store(out_ptr + base + offs, result, mask=vmask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[-1]
        if x.dim() == 1:
            x2d = x
            num_rows = 1
            flat_shape = (1, M)
        else:
            lead = x.numel() // M
            x2d = x.reshape(lead, M)
            num_rows = lead
            flat_shape = x2d.shape
        out = torch.empty_like(x2d)
        BLOCK_M = _next_pow2(M)
        _sort_gather_add_kernel[(num_rows,)](x2d, self.addend, out, M, BLOCK_M=BLOCK_M)
        if x.dim() == 1:
            return out.reshape(x.shape)
        return out.reshape(x.shape)
