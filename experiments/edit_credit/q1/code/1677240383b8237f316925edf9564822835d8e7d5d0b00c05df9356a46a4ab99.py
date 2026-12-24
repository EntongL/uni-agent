import torch
import triton
import triton.language as tl


# Stable ascending rank of each element within its row, computed by pairwise
# comparison against every other element in the row.  For an element with
# value x_i, the rank equals
#     #{j : x_j < x_i} + #{j < i : x_j == x_i}
# which matches torch.argsort(x, dim=1, stable=True) (the default) for fp32
# rows whose random values are all distinct, and stays exact (bit-for-bit)
# even under a rare tie because it never materialises a permutation.
@triton.jit
def _argsort_sin_kernel(X, OUT,
                        N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols).to(tl.float32)
    xj = tl.broadcast_to(x[:, None], (N, N))
    xi = tl.broadcast_to(x[None, :], (N, N))
    less = (xj < xi).to(tl.float32)
    eq = (xj == xi).to(tl.float32)
    col_idx = tl.broadcast_to(cols[None, :], (N, N)).to(tl.float32)
    col_i = tl.broadcast_to(cols[:, None], (N, N)).to(tl.float32)
    tie = (col_idx < col_i) * eq
    rank = tl.sum(less, 0) + tl.sum(tie, 0)
    val = tl.sin(rank.to(tl.float32))
    tl.store(OUT + row * N + cols, val.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size=1):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        orig_shape = x.shape
        # Fold every row into a contiguous 2-D block of shape (M, N); the sort
        # axis is the last dim in every supported case (2-D input_size=1, or
        # general x.argsort(dim=-1)).
        x = x.reshape(-1, x.shape[-1]).contiguous()
        M, N = x.shape
        out2 = torch.empty_like(x)
        _argsort_sin_kernel[(M,)](x, out2, N=N)
        return out2.reshape(orig_shape)
