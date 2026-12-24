import torch
import triton
import triton.language as tl


@triton.jit
def _sort_add_kernel(X, OUT, ADD, NS: tl.constexpr, P: tl.constexpr):
    POS = 1e30
    ii = tl.arange(0, P)[:, None]
    jj = tl.arange(0, P)[None, :]
    valid_i = ii < NS
    valid_j = jj < NS
    base_i = tl.load(X + ii, mask=valid_i, other=0.0)      # (P,1)
    base_j = tl.load(X + jj, mask=valid_j, other=0.0)      # (1,P)
    xi = tl.where(valid_i, base_i, POS)                    # (P,1)
    xj = tl.where(valid_j, base_j, POS)                    # (1,P)
    less = (xj < xi)                                       # (P,P): x[j] < x[i]
    tie = ((xj == xi) & (jj < ii))                         # (P,P): x[j]==x[i] and j<i
    before = (less | tie).to(tl.int32)
    rank = tl.sum(before, axis=1)                          # (P,) rank[i]
    G = (rank[:, None] == tl.arange(0, P)[None, :])        # (P,P) G[i,j]
    contrib = base_i * G.to(base_i.dtype)                  # (P,P)
    sorted_val = tl.sum(contrib, axis=0)                   # (P,)
    addv = tl.min(tl.load(ADD + tl.arange(0, 1)))
    res = sorted_val + addv
    tl.store(OUT + tl.arange(0, P), res, mask=tl.arange(0, P) < NS)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))
        self._ns = int(vector_size)
        self._p = triton.next_power_of_2(max(1, int(vector_size)))

    def forward(self, x):
        out = torch.empty_like(x)
        _sort_add_kernel[(1,)](x, out, self.addend, NS=self._ns, P=self._p)
        return out
