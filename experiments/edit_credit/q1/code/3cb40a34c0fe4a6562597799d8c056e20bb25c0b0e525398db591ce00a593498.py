import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rhe(x):
    # round half to even (banker's), matches torch.round
    fl = tl.floor(x)
    frac = x - fl
    up = tl.ceil(x)
    # if frac == 0.5, choose even integer between fl and up
    is_half = frac == 0.5
    fl_even = (fl.to(tl.int32) & 1) == 0
    up_even = (up.to(tl.int32) & 1) == 0
    pick_up = (frac > 0.5) | (is_half & up_even)
    return tl.where(pick_up, up, fl)


@triton.jit
def _emb_round_kernel(W, IDX, OUT, E, N,
                      BLOCK_E: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    e_off = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    e_mask = e_off < E
    n_mask = n_off < N
    both = e_mask & n_mask

    idx_row = tl.load(IDX + n_off, mask=n_mask, other=0)
    base = W + idx_row[:, None] * E + e_off[None, :]
    val = tl.load(base, mask=both[:, None], other=0.0)
    r = _rhe(val)
    tl.store(OUT + n_off[:, None] * E + e_off[None, :], r, mask=both[:, None])


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        W = self.embedding.weight
        E = W.shape[1]
        x2 = x.reshape(-1)
        N = x2.shape[0]
        idx = x2.contiguous()
        if idx.dtype != torch.int32:
            idx = idx.to(torch.int32)
        out = torch.empty((N, E), dtype=W.dtype, device=W.device)
        if N == 0:
            return out.reshape(x.shape + (E,))
        BLOCK_E = triton.next_power_of_2(max(1, E))
        BLOCK_N = 32
        grid = (triton.cdiv(E, BLOCK_E), triton.cdiv(N, BLOCK_N))
        _emb_round_kernel[grid](W, idx, out, E, N, BLOCK_E=BLOCK_E, BLOCK_N=BLOCK_N)
        return out.reshape(x.shape + (E,))
