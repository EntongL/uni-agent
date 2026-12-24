import torch
import triton
import triton.language as tl


@triton.jit
def _sort_add_kernel(X, OUT, ADD, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    addend = tl.load(ADD)
    avail = tl.where(mask, 1, 0)
    for j in range(BLOCK_SIZE):
        cand = tl.where(avail == 1, x, float("inf"))
        m = tl.min(cand)
        ismin = (cand == m) & (avail == 1)
        idx = tl.where(ismin, offs, BLOCK_SIZE)
        pick = tl.min(idx)
        remove = (offs == pick)
        avail = tl.where(remove, 0, avail)
        tl.store(OUT + j, m + addend, mask=(j < N))


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))
        self._block_size = triton.next_power_of_2(max(1, vector_size))

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        _sort_add_kernel[(1,)](x, out, self.addend, N, BLOCK_SIZE=self._block_size)
        return out
