import torch
import triton
import triton.language as tl


@triton.jit
def _row_sort_add(X, ADD, OUT, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    vals = tl.load(base + offs, mask=mask, other=float("inf"))

    # Selection sort over the masked tail. Masked lanes carry +inf so they are
    # never chosen while real elements remain. For each output position p we take
    # the min of the not-yet-used remaining values and mark its lowest index used.
    rem = vals
    srt = tl.zeros([BLOCK_SIZE], dtype=vals.dtype)
    used = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for p in tl.range(0, K):
        cand = tl.where(used, float("inf"), rem)
        m = tl.min(cand)
        eq = (cand == m) & (~used)
        idxbig = tl.where(eq, offs, BLOCK_SIZE)
        chosen_idx = tl.min(idxbig)
        chosen_mask = offs == chosen_idx
        srt = tl.where(offs == p, m, srt)
        used = used | chosen_mask
    addval = tl.load(ADD)
    res = srt + addval
    tl.store(OUT + row * K + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        x = x.contiguous()
        K = self.vector_size
        x2 = x.reshape(-1, K)
        N = x2.shape[0]
        out2 = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(max(2, K))
        _row_sort_add[(N,)](x2, self.addend, out2, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out2.reshape(x.shape)
