import torch
import triton
import triton.language as tl


@triton.jit
def _row_sort_add(X, OUT, addend, K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    inb = offs < K
    rd = tl.where(inb, offs, 0)
    base = X + row * K
    raw = tl.load(base + rd)
    BIG = 3.0e38
    vals = tl.where(inb, raw, BIG)

    rem = vals
    srt = tl.zeros([BLOCK_SIZE], dtype=vals.dtype)
    used = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for p in tl.range(0, K):
        cand = tl.where(used, BIG, rem)
        m = tl.min(cand)
        eq = (cand == m) & (~used)
        idxbig = tl.where(eq, offs, BLOCK_SIZE + 1)
        chosen_idx = tl.min(idxbig)
        chosen_mask = offs == chosen_idx
        srt = tl.where(offs == p, m, srt)
        used = used | chosen_mask

    res = srt + addend
    tl.store(OUT + row * K + offs, res, mask=inb)


def _block_for(K):
    b = 1
    while b < K:
        b = b * 2
    if b < 2:
        b = 2
    return b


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
        BLOCK_SIZE = _block_for(K)
        _row_sort_add[(N,)](x2, out2, float(self.addend.item()), K=K, BLOCK_SIZE=BLOCK_SIZE)
        return out2.reshape(x.shape)
