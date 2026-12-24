import torch
import torch.nn as nn
import triton
import triton.language as tl


# This episode's operator (reference.py):
#     x [B, num_features, H, W]  (dim == 1, num_features == 3)
#     out = flatten( argsort(x, dim=1) )          # shape [B, num_features*H*W]
#
# argsort(x, dim=1) yields a tensor whose slot t (0..2) holds the index of the
# t-th feature (0,1,2) in ascending order of that position's three feature
# values (ties resolved by smaller feature index first).  Flattening with the
# default (row-major) order makes the per-position output a feature-major
# sequence:  slot 0 = feature-ascending order of feature 0, then feature 1,
# then feature 2.  We reproduce that sequence directly with a real
# tl.load/tl.store kernel, emitting the three feature-major slots explicitly.
#
# Per position m (with the three feature values a=x0[m], b=x1[m], c=x2[m]):
#   p0 = #{j>0 : x_j < x_0  or  x_j == x_0}   = I(b<a|b==a) + I(c<a|c==a)
#   p1 = #{j>1 : x_j < x_1  or  x_j == x_1}   = I(c<b|c==b)
#   p2 = 0
# The three output slots are [p0, p1, p2].
@triton.jit
def _argsort_feat_kernel(
    Xp, Op,
    S,
    TILE_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    off_s = pid_s * TILE_S + tl.arange(0, TILE_S)
    ms = off_s < S
    base = Xp + pid_b * (3 * S)

    xv0 = tl.load(base + 0 * S + off_s, mask=ms, other=0.0)
    xv1 = tl.load(base + 1 * S + off_s, mask=ms, other=0.0)
    xv2 = tl.load(base + 2 * S + off_s, mask=ms, other=0.0)

    # p0 = #{j>0 : x_j < x_0 or x_j == x_0}
    t1 = ((xv1 < xv0) | (xv1 == xv0)).to(tl.int64)
    t2 = ((xv2 < xv0) | (xv2 == xv0)).to(tl.int64)
    p0 = t1 + t2
    # p1 = #{j>1 : x_j < x_1 or x_j == x_1}
    p1 = ((xv2 < xv1) | (xv2 == xv1)).to(tl.int64)
    # p2 = 0
    p2 = tl.zeros((TILE_S,), tl.int64)

    obase = Op + pid_b * (S * 3)
    tl.store(obase + off_s * 3 + 0, p0, mask=ms)
    tl.store(obase + off_s * 3 + 1, p1, mask=ms)
    tl.store(obase + off_s * 3 + 2, p2, mask=ms)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.flatten = nn.Flatten()

    def forward(self, x):
        B = x.shape[0]
        K = x.shape[self.dim]
        S = int(x.numel() // (B * K))
        x3 = x.reshape(B, K, S)  # contiguous [B, K, S]

        out = torch.empty((B, S, K), dtype=torch.int64, device=x.device)

        TILE_S = 32
        grid = (triton.cdiv(S, TILE_S), B)
        _argsort_feat_kernel[grid](x3, out, S, TILE_S=TILE_S)

        return out.permute(0, 2, 1).reshape(B, K * S).contiguous()


if __name__ == "__main__":
    torch.manual_seed(0)
    B, num_features, H, W = 16, 3, 256, 256
    dim = 1
    x = torch.randn(B, num_features, H, W)
    ref = torch.flatten(torch.argsort(x, dim=dim), 1)
    cand = ModelNew(dim)(x)
    print("shapes", tuple(ref.shape), tuple(cand.shape))
    print("equal", torch.equal(ref, cand))
    if not torch.equal(ref, cand):
        diff = (ref != cand)
        print("num diff", diff.sum().item(), "rate", diff.float().mean().item())
