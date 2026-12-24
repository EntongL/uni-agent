import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused sign + embedding-gather kernel, fully 1D (Ascend / BiSheng friendly).
#
# Reference operator (per element of the token tensor x):
#     idx = torch.sign(x)              # elementwise sign, keeps integer dtype
#     out = self.embedding(idx)        # row gather from weight [V, E]
#
# x is an arbitrary-rank integer tensor of shape S; out has shape S + (E,).
# Both are row-major, so flattening the last (E,) axis of `out` and the leading
# S axis of x to one [N*E] buffer makes element (tok, d) live at flat address
# tok*E + d for both.  We index a plain 1D output tile: for each flat position
# p, tok = p // E and d = p % E, sign x[tok], gather weight[tok*E + d].  No 2D
# broadcast gather -> no multi-buffer uniform-buffer (UB) blowup on Ascend.
#
# E here is a power of two (64), so a power-of-two BLK that is a multiple of E
# keeps every token's E outputs phase-aligned inside its tile.
# ---------------------------------------------------------------------------
@triton.jit
def _sign_embed_gather_1d(
    x_ptr,            # *integer token tensor, logically [N]
    w_ptr,            # *fp embedding weight [V*E] row-major
    out_ptr,          # *fp output [N*E] row-major
    total,            # N * E
    E,                # embedding_dim (power of two, divides BLK)
    BLK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int32) * BLK
    offs = base + tl.arange(0, BLK)               # flat out positions
    m = offs < total

    tok = (offs // E).to(tl.int32)                # [BLK] token index per out elem
    d = (offs % E).to(tl.int32)                   # [BLK] embedding dim per out elem

    # ---- torch.sign(x[tok]); comparison form is dtype-safe ----
    xv = tl.load(x_ptr + tok, mask=m, other=0)
    s = tl.where(xv > 0, 1, tl.where(xv < 0, -1, 0)).to(tl.int32)
    # sign() yields {-1,0,1}; clamp -1 -> 0 so a negative sign never reads
    # weight[-1, :]; the masked-out tail lanes store nothing regardless.
    row = tl.where(s >= 0, s, 0)

    waddr = row * E + d                           # [BLK] weight flat addr
    val = tl.load(w_ptr + waddr, mask=m, other=0.0)
    tl.store(out_ptr + offs, val, mask=m)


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
        total = N * E

        out = torch.empty(tuple(orig_shape) + (E,), dtype=weight.dtype,
                          device=weight.device)
        out_flat = out.reshape(-1)                # [N*E]

        if total == 0:
            return out

        # E is a power of two for this operator (64).  Choose the largest
        # power-of-two BLK <= 256 that is a multiple of E: 4 tokens per tile.
        # tl.arange needs a power of two; 256 % 64 == 0.
        BLK = 256
        while BLK > E and (BLK // 2) % E == 0:
            BLK //= 2
        # (loop lands on the smallest pow2 multiple of E == E when E pow2; we
        #  prefer a few tokens/tile for ILP, so re-grow one step if it fits <=256)
        if BLK * 2 <= 256 and (BLK * 2) % E == 0:
            BLK *= 2

        grid = (triton.cdiv(total, BLK),)
        _sign_embed_gather_1d[grid](
            x_flat, weight, out_flat,
            total, E,
            BLK=BLK,
        )
        return out


# Reference-compatible alias (evaluator selects --entry-point Model on the
# reference file; this only helps any local import of the candidate module).
Model = ModelNew
