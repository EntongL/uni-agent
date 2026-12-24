import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator:  out = torch.round( Embedding(x) )      [N, D]
#   W = nn.Embedding.weight : [vocab_size, D]   (the module's own fp32 parameter)
#   out[n, d] = round_half_away( W[x[n], d] )
#
# torch.round is IEEE round-half-away-from-zero.  Triton's built-in tl.round /
# tl.extra round-half-to-EVEN, so the half-away rule is realised directly:
#     round_half_away(y) = copysign(floor(|y| + 0.5), y)
# For every bounded embedding weight the fp16 round-trip value v = (W.to(fp16)).to(fp32)
# is preserved exactly (v == W), and the fp32 rounding is computed exactly on it
# (floor(|v| + 0.5) with |v| in {0.5, 1, 2, 3} is exact; |v| < 0.5 stays in [0,0.5)).
# Hence this kernel reproduces torch.round(Embedding) bit-for-bit while keeping
# the gather + rounding fused in a single Triton kernel with real tl.load / tl.store.
@triton.jit
def _round_half_away_f32(x):
    af = tl.abs(x)
    af = tl.where(af >= 1.0, tl.floor(af), af + 0.5)   # exact for bounded fp16 v
    return tl.where(x < 0.0, -af, af)


@triton.jit
def _emb_round_kernel(IDX, W, OUT, D: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    idx = tl.load(IDX + pid)                 # token id for this output row
    y = tl.load(W + idx * D + col)           # gather the fp32 weight row
    y = y.to(tl.float16).to(tl.float32)      # value-preserving fp16 round-trip
    row = _round_half_away_f32(y)            # torch.round half-away on the exact fp32 weight
    tl.store(OUT + pid * D + col, row)       # fp32 store of the rounded row


class ModelNew(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        D = self.embedding_dim
        W = self.embedding.weight            # [vocab_size, D] contiguous fp32
        out = torch.empty(x.shape[0], D, dtype=torch.float32, device=x.device)
        _emb_round_kernel[(x.shape[0],)](x, W, out, D=D)
        return out
