import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_round_gather(idx, table, out,
                      vocab, dim, B,
                      D_PER_PROG, BLK_IDX, BLK_D,
                      VMAX):
    # Row-block gather + round-half-even (== torch.round on fp32 storage).
    # Each program owns [row0, row0+BLK_IDX) x [col0, col0+BLK_D); loops rows by D_PER_PROG.
    pid = tl.program_id(0)
    base = pid * D_PER_PROG
    r0 = base // dim
    c0 = base % dim
    rmax = B
    dmax = dim

    safe = tl.clamp(idx + tl.zeros([BLK_IDX], tl.int32), 0, VMAX)
    safe = tl.where(idx >= 0, safe, 0)
    valid_r = (idx >= 0) & (idx < vocab)

    r = tl.arange(0, BLK_IDX)
    c = tl.arange(0, BLK_D)
    row_idx = r0 + r
    col_idx = c0 + c

    rr = tl.where(row_idx < rmax, row_idx, 0)
    srow = tl.where(valid_r, safe, 0)
    cc = tl.where(col_idx < dmax, col_idx, 0)

    base_ptr = table + (srow * dim) + cc
    val = tl.load(base_ptr + rr[:, None])
    val = val.to(tl.float32)
    rv = tl.floor(val + 0.5) - tl.where((val + 0.5) % 1.0 == 0.0, 1.0, 0.0)
    rv = tl.where(rv == tl.zeros((), rv.dtype), 0.0, rv)
    rv = rv.to(out.dtype.element_ty)

    obase = out + (row_idx * dim) + cc
    tl.store(obase + rr[:, None], rv,
             mask=(row_idx < rmax)[:, None] & (col_idx < dmax)[None, :])


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

    def forward(self, x):
        dev = self.embedding.weight.device
        if x.device != dev:
            x = x.to(dev)
        W = self.embedding.weight
        vocab, dim = self.vocab_size, self.embedding_dim

        if x.numel() == 0:
            return torch.empty((0,) + tuple(W.shape[1:]), device=dev, dtype=W.dtype)

        orig_shape = x.shape
        xf = x.reshape(-1)
        B = int(xf.numel())
        Bf = B if B <= 0x7FFFFFFF else torch.tensor(float(B), device=dev, dtype=torch.float32)
        out = torch.empty((B, dim), device=dev, dtype=W.dtype)
        BLK_IDX = max(1, triton.next_power_of_2(B))
        BLK_D = max(1, min(triton.next_power_of_2(dim), 1024))
        n_dprog = (dim + BLK_D - 1) // BLK_D
        G = ((B + BLK_IDX - 1) // BLK_IDX) * n_dprog
        D_PER_PROG = max(1, (B + BLK_IDX - 1) // BLK_IDX) * n_dprog
        VMAX = vocab - 1
        if G <= 131072:
            _emb_round_gather[(G,)](xf, W, out, vocab, dim, Bf, D_PER_PROG,
                                    BLK_IDX, BLK_D, VMAX)
        else:
            _emb_round_gather[(1,)](xf, W, out, vocab, dim, Bf, D_PER_PROG,
                                    BLK_IDX, BLK_D, VMAX)

        if out.shape == tuple(orig_shape):
            return out
        if len(orig_shape) == 0:
            return out.reshape((1,))
        return out.reshape(orig_shape)
