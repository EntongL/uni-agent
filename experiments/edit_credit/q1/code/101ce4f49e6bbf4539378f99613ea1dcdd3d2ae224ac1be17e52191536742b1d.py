import torch
import triton
import triton.language as tl


# Reference operator (dimension == 1, 2D input [M, K]):
#   argsort(x,1) -> gather(x,1,idx) -> flip(...,[1])  ==  each row sorted DESCENDING (values).
#
# Reproduced with a per-row selection pass needing no cross-lane swap / in-register
# gather: repeatedly emit the largest still-unselected value (ties broken by smallest
# original column index, which only orders identical values and never changes the
# emitted value sequence). O(K) live data, O(M*K^2) work. Real tl.load / tl.store.


@triton.jit
def _row_desc_sort_kernel(Xptr, Optr, K, Kc: tl.constexpr):
    row = tl.program_id(0)
    base = Xptr + row * K
    obase = Optr + row * K

    offs = tl.arange(0, Kc)
    v = tl.load(base + offs)                      # fp32 row values, lane == column

    NEG_INF = float("-inf")
    sel = tl.zeros([Kc], dtype=tl.int1)           # consumed[offs]
    ix = offs

    for _s in tl.range(0, Kc):
        active = (sel == 0)
        cand = tl.where(active, v, NEG_INF)
        m = tl.max(cand)                          # largest remaining value
        eqact = active & (v == m)
        pick_idx = tl.min(tl.where(eqact, ix, Kc))  # smallest orig col among ties
        sel = sel | (ix == pick_idx)
        tl.store(obase + _s, m)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x):
        M, K = x.shape
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        _row_desc_sort_kernel[(M,)](x, out, K, Kc=K)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [1]
