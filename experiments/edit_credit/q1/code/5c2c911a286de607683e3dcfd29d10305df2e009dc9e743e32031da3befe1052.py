import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_embed_gather_one(x_ptr, w_ptr, out_ptr, V, ED, BLOCK_ED: tl.constexpr):
    i = tl.program_id(0)
    xv = tl.load(x_ptr + i)
    pos = xv > 0
    neg = xv < 0
    s = tl.where(pos, 1, tl.where(neg, -1, 0))
    idx = s.to(tl.int64)
    idx = tl.where(idx < 0, idx + V, idx)
    offs_ed = tl.arange(0, BLOCK_ED)
    mask_ed = offs_ed < ED
    base = idx * ED
    row = tl.load(w_ptr + base + offs_ed, mask=mask_ed)
    tl.store(out_ptr + i * ED + offs_ed, row, mask=mask_ed)


@triton.jit
def _sign_embed_gather_loop(x_ptr, w_ptr, out_ptr, N, V, ED,
                            ROWS_PER_PROG, BLOCK_ED: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * ROWS_PER_PROG
    offs_ed = tl.arange(0, BLOCK_ED)
    mask_ed = offs_ed < ED
    for r in tl.range(ROWS_PER_PROG):
        i = row0 + r
        active = i < N
        i_clamped = tl.where(active, i, 0)
        xv = tl.load(x_ptr + i_clamped, mask=active)
        pos = xv > 0
        neg = xv < 0
        s = tl.where(pos, 1, tl.where(neg, -1, 0))
        idx = s.to(tl.int64)
        idx = tl.where(idx < 0, idx + V, idx)
        base = idx * ED
        row = tl.load(w_ptr + base + offs_ed, mask=mask_ed & active)
        tl.store(out_ptr + i * ED + offs_ed, row, mask=mask_ed & active)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self._ED = embedding_dim
        self._V = vocab_size

    def forward(self, x):
        ED = self._ED
        V = self._V
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out_flat = torch.empty((N, ED), device=x.device,
                               dtype=self.embedding.weight.dtype)
        if N == 0:
            return out_flat.reshape(*orig_shape, ED)

        BLOCK_ED = triton.next_power_of_2(ED)
        w_ptr = self.embedding.weight

        if N <= 65535:
            _sign_embed_gather_one[(N,)](
                x_flat, w_ptr, out_flat, V, ED,
                BLOCK_ED=BLOCK_ED,
            )
        else:
            MAX_PROG = 8192
            ROWS_PER_PROG = triton.cdiv(N, MAX_PROG)
            GP = triton.cdiv(N, ROWS_PER_PROG)
            _sign_embed_gather_loop[(GP,)](
                x_flat, w_ptr, out_flat, N, V, ED,
                ROWS_PER_PROG, BLOCK_ED=BLOCK_ED,
            )
        return out_flat.reshape(*orig_shape, ED)
