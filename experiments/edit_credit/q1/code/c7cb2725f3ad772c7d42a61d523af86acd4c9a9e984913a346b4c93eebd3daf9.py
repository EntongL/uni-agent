import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GLU(dim=1) + abs + bias-add for an (N, C, S...) input.
#
# GLU(dim=1) splits channel axis C into two halves (Cg = C//2):
#     xg = x[:, :Cg, ...]
#     xe = x[:, Cg:, ...]
#     g  = xg * sigmoid(xe)                 # shape (N, Cg, S...)
# out  = abs(g) + bias[b]                   # bias broadcast over (N, S...)
#
# The evaluator feeds a contiguous 4-D (N, C, H, W) tensor, so the kernel below
# indexes the source directly with per-element flat-index decomposition.  We keep
# a generic flat-stride path (works for any leading (N, C) + trailing spatial rank
# folded into one contiguous tail of length S) so the math stays identical and the
# whole forward runs as a single Triton launch with tl.load / tl.store.
#
#   Source is contiguous (N, C, S) where S = product of spatial dims.
#     element (n, ch, s) lives at  n*(C*S) + ch*S + s
#   Output is contiguous (N, Cg, S):
#     element (n, b, s) flat out-idx i = (n*Cg + b)*S + s
#     xg src = n*(C*S) + b*S + s
#     xe src = n*(C*S) + (b+Cg)*S + s


@triton.jit
def _glu_abs_bias_fused(
    x_ptr,        # *src  contiguous (N, C, S)
    bias_ptr,     # *src  (Cg,) broadcast bias (already summed/expanded over b)
    out_ptr,      # *dst  contiguous (N, Cg, S)
    TOTAL,        # N * Cg * S
    N, Cg, S,     # logical dims (channel split point implicit = Cg)
    CS,           # C * S  (= 2*Cg*S)
    CgS,          # Cg * S (channel-block size per plane)
    S_,           # spatial tail length S (kept distinct name to avoid shadow tl.S?)
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    off64 = base + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    i = off64                                   # flat out index (n*Cg + b)*S + s
    m = off64 < TOTAL.to(tl.int64)

    n_f = (off64 // (Cg * S))                   # batch n (int)
    rem_n = off64 - n_f * (Cg * S)              # b*S + s
    b_f = (rem_n // S)                          # feature b in [0, Cg)
    s_f = rem_n - b_f * S                       # spatial s in [0, S)

    nb = n_f.to(tl.int64)
    bf = b_f.to(tl.int64)
    sf = s_f.to(tl.int64)

    plane = nb * (2 * CgS) + sf                 # n*(2*Cg*S) + s
    cg_src = plane + bf * S                     # xg at channel b
    xe_src = cg_src + CgS                       # xe at channel b + Cg

    xg = tl.load(x_ptr + cg_src, mask=m, other=0.0)
    xe = tl.load(x_ptr + xe_src, mask=m, other=0.0)

    val = xg * tl.sigmoid(xe)
    val = tl.abs(val)

    bbias = tl.load(bias_ptr + bf, mask=m, other=0.0)
    val = val + bbias

    tl.store(out_ptr + off64, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = int(in_features)

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        nd = len(shp)
        C = shp[1]
        Cg = C // 2

        # Fold everything after the channel axis into one contiguous spatial tail S.
        # Leading batch axis is shp[0]; remaining spatial axes are shp[2:].
        # Reshape to a logical (N, C, S) view WITHOUT copying (contiguous guarantees ok).
        N = shp[0]
        Sprod = 1
        for d in shp[2:]:
            Sprod *= int(d)
        S = Sprod if Sprod != 0 else 1

        xf = x.reshape(N, C, S)                 # (N, C, S), contiguous

        # bias is shaped like (Cg, *ones over spatial) in reference; flatten to (Cg,)
        bias_b = self.bias.reshape(-1).contiguous()
        assert bias_b.numel() == Cg, f"bias numel {bias_b.numel()} != Cg {Cg}"

        out_elems = N * Cg * S
        out = torch.empty((N, Cg, S), device=x.device, dtype=x.dtype)

        CS = C * S
        CgS = Cg * S
        TOTAL = out_elems

        BLOCK_SIZE = 8192
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)

        _glu_abs_bias_fused[grid](
            xf, bias_b, out,
            TOTAL, N, Cg, S,
            CS, CgS, S,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=16,
        )

        # Restore the reference output shape (drop folded spatial tail back to shp[2:]).
        tail_shape = tuple(int(d) for d in shp[2:])
        out_shape = (N, Cg) + (tail_shape if tail_shape else ())
        return out.reshape(out_shape)
