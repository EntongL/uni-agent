import torch
import triton
import triton.language as tl


@triton.jit
def _sort_add_kernel(X, OUT, ADD, NS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NS
    NEG = -1e30
    x = tl.load(X + offs, mask=mask, other=NEG)
    # load addend as a 1-element 1-d vector to avoid a 0-d scalar load
    a1 = tl.load(ADD + tl.arange(0, 1))
    addv = tl.min(a1)
    vals = x
    avail = tl.where(mask, 1, 0)
    res = tl.zeros([BLOCK_SIZE], dtype=x.dtype)
    for j in range(NS):
        cand = tl.where(avail == 1, vals, NEG)
        m = tl.min(cand)
        ismin = (cand == m) & (avail == 1)
        idx = tl.where(ismin, offs, BLOCK_SIZE)
        pick = tl.min(idx)
        remove = (offs == pick)
        avail = tl.where(remove, 0, avail)
        res = tl.where(offs == j, m + addv, res)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))
        self._ns = int(vector_size)
        self._block_size = triton.next_power_of_2(max(1, int(vector_size)))

    def forward(self, x):
        out = torch.empty_like(x)
        _sort_add_kernel[(1,)](x, out, self.addend, NS=self._ns, BLOCK_SIZE=self._block_size)
        return out
