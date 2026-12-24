import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_dyn_kernel(X, W, Bp, Y, eps, C, N, S, M, G, CPG, BLOCK_S: tl.constexpr):
    # Grid: (B, G, s_tiles).  Each program owns one (b, group, s_tile).
    #
    # x layout [B, C, S] contiguous (channel-major);  X + b*(C*S) + c*S + s.
    # Group g covers channels [g*CPG, (g+1)*CPG);  the group reduction domain
    # is the flat contiguous run [g*CPG*S, (g+1)*CPG*S) of length N = CPG*S.
    # Within that run the group's channels are a CONTIGUOUS [CPG, S] sub-block,
    # so a channel block [c0, c0+BC) lives at run-offset c0*S + s and maps to
    # channel index (g*CPG + c0 + bc) for affine lookup.  Everything is dynamic
    # (no tl.arange over C), so CPG / C / S are all runtime values.
    b = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    st = tl.program_id(2)

    s0 = st * BLOCK_S
    sc = s0 + tl.arange(0, BLOCK_S)
    s_mask = sc < S

    BC = BLOCK_S                       # channels per block (dynamic-safe pow2)
    c_base = g * CPG                   # channel index of group start
    g_off = (c_base * S).to(tl.int64)  # flat offset of group start in X/Y
    rowbase = (b * (C * S) + g_off).to(tl.int64)

    # ---- Phase 1: mean/rstd over the whole group domain [CPG, S] ----
    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_S], dtype=tl.float32)
    for c0 in range(0, CPG, BC):
        cc = c0 + tl.arange(0, BC)
        cm = cc < CPG
        lin = (cc.to(tl.int64) * S)[:, None] + sc[None, :]
        mask2d = cm[:, None] & s_mask[None, :]
        xblk = tl.load(X + rowbase + lin, mask=mask2d, other=0.0).to(tl.float32)
        acc += tl.sum(xblk, axis=1)
        acc2 += tl.sum(xblk * xblk, axis=1)
    mean = tl.sum(acc) / N
    var = tl.sum(acc2) / N - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- Phase 2: normalize this (b, group, s_tile) slab and store ----
    for c0 in range(0, CPG, BC):
        cc = c0 + tl.arange(0, BC)
        cm = cc < CPG
        lin = (cc.to(tl.int64) * S)[:, None] + sc[None, :]
        mask2d = cm[:, None] & s_mask[None, :]
        xblk = tl.load(X + rowbase + lin, mask=mask2d, other=0.0).to(tl.float32)
        widx = (c_base + c0 + tl.arange(0, BC)) % C
        bidx = (c_base + c0 + tl.arange(0, BC)) % C
        wc = tl.load(W + widx, mask=cm, other=1.0).to(tl.float32)
        bc = tl.load(Bp + bidx, mask=cm, other=0.0).to(tl.float32)
        out = (xblk - mean) * rstd * wc[:, None] + bc[:, None]
        tl.store(Y + rowbase + lin, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.affine = affine
        # nn.GroupNorm(num_groups=num_features, num_channels=num_features, eps, affine).
        # weight/bias default to ones/zeros (identical to the reference defaults).
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        B = x.shape[0]
        C = x.shape[1]
        S = x.numel() // (B * C)
        G = self.num_features            # num_groups == num_features == C (reference)
        G = C if G is None or G > C else G
        G = G if G > 0 else 1
        CPG = (C + G - 1) // G
        N = CPG * S
        y = torch.empty_like(x)

        BLOCK_S = 64
        s_tiles = triton.cdiv(S, BLOCK_S)
        grid = (B, G, s_tiles)
        _gn_dyn_kernel[grid](
            x, self.weight, self.bias, y, self.eps,
            C, N, S, G, CPG, BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        return y
