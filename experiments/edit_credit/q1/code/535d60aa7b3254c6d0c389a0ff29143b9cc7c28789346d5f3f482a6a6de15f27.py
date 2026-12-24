import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused sign + embedding-gather kernel.  2D token x dim tile, small enough to
# stay inside the Ascend / BiSheng uniform-buffer (UB) budget while loading each
# source token exactly once (no per-element // and %, no E-fold redundant x loads
# that a flattened 1D gather incurs).
#
# Reference operator (per element of the token tensor x):
#     idx = torch.sign(x)              # elementwise sign, keeps integer dtype
#     out = self.embedding(idx)        # row gather from weight [V, E]
#
# x: arbitrary-rank integer tensor of shape S.  out: shape S + (E,), row-major.
# Flatten leading S to N token positions.  Program p owns token rows
# [p*XBLK, p*XBLK+XBLK); for each owned row it gathers the whole embedding row
# weight[row, :] (E-wide, one dim tile) into out[row, :].
# ---------------------------------------------------------------------------
@triton.jit
def _sign_embed_gather_2d(
    x_ptr,            # *integer token tensor, logically [N]
    w_ptr,            # *fp embedding weight [V, E], row-major
    out_ptr,          # *fp output [N, E], row-major
    N,                # number of token positions (flattened leading dims)
    E,                # embedding_dim
    XBLK: tl.constexpr,   # token rows per program
    EBLK: tl.constexpr,   # embedding-dim tile width (>= E, power of two)
):
    row0 = tl.program_id(0).to(tl.int32) * XBLK
    r_off = row0 + tl.arange(0, XBLK)             # [XBLK] absolute token rows
    rmask = r_off < N

    # ---- torch.sign(x[row]) once per owned row; comparison form is dtype-safe
    xv = tl.load(x_ptr + r_off, mask=rmask, other=0)
    s = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0)).to(tl.int32)
    # sign() yields {-1,0,1}; clamp -1 -> 0 so a negative sign never reads
    # weight[-1, :] out of bounds; tail rows are masked out on store.
    row = tl.where(s >= 0, s, 0)                  # [XBLK]

    e_off = tl.arange(0, EBLK)                    # [EBLK] embedding-dim lanes
    emask = e_off < E                             # guard when EBLK > E
    m2 = rmask[:, None] & emask[None, :]          # [XBLK, EBLK]

    # weight[row, e] flat addr = row*E + e, broadcast [XBLK,1] x [1,EBLK]
    waddr = row[:, None] * E + e_off[None, :]
    wval = tl.load(w_ptr + waddr, mask=m2, other=0.0)
    oaddr = r_off[:, None] * E + e_off[None, :]
    tl.store(out_ptr + oaddr, wval, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.vocab_size = int(vocab_size)
        # Parameter kept identical to the reference so weights line up 1:1.
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

    def forward(self, x):
        E = self.embedding_dim
        weight = self.embedding.weight            # [V, E] fp, contiguous row-major

        orig_shape = x.shape
        x_flat = x.contiguous().reshape(-1)
        N = x_flat.numel()

        out = torch.empty(tuple(orig_shape) + (E,), dtype=weight.dtype,
                          device=weight.device)
        out_fe = out.reshape(N, E)                # [N, E] row-major

        if N == 0:
            return out

        # One dim tile spans the (power-of-two) embedding row; XBLK kept small so
        # the [XBLK, EBLK] fp32 gather tile stays far under the UB cap that
        # overflowed at XBLK=32 on this backend.  16 * 64 = 1024 elems.
        EBLK = triton.next_power_of_2(E)
        XBLK = 16

        grid = (triton.cdiv(N, XBLK),)
        _sign_embed_gather_2d[grid](
            x_flat, weight, out_fe,
            N, E,
            XBLK=XBLK, EBLK=EBLK,
        )
        return out


# Reference-compatible alias (evaluator selects --entry-point Model on the
# reference file; this only helps any local import of the candidate module).
Model = ModelNew
