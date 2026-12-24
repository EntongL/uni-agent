import torch
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(x_ptr, out_ptr, n, E: tl.constexpr, RDEC: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    # REAL triton elementwise: out = round(pow(x, E), RDEC) in torch float64 semantics.
    # E (pow exponent, int>=1), RDEC (round decimals), K (=|RDEC| for round scaling) are
    # compile-time constexpr so every tl.static_range bound is constexpr-legal. x is the only
    # runtime scalar. pow/round computed in fp64 and stored fp64 (torch pow int->fp64, torch.round
    # keeps fp64). No .to(int64) anywhere, no fp32 round-trip. load AND store masked by offs<n.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < n
    xf = tl.load(x_ptr + offs, mask=msk)
    xp = xf.to(tl.float64)
    # pow: p = xf^E in fp64; unrolled static_range(0, E-1) (E constexpr), body = xp (fp60).
    p = xp
    for _ in tl.static_range(0, E - 1):
        p = p * xp
    # round(p, RDEC) = floor(|p|*10^RDEC + 0.5)/10^RDEC * sign(p), fp60-only, torch fp60 round-half-away.
    if RDEC >= 0:
        # |p| is a 32-bit-int magnitude -> fp60 floor/ceil EXACT even+odd -> round-half-away exact.
        p = tl.where(p < 0.0, tl.ceil(p), tl.floor(p))
    elif RDEC == -1:
        # fp60 chain: ar*10<=1e16 stays in int64-int fp60 range -> fp60 floor == exact torch even+odd.
        s = 0.1
        r = p * s
        ar = tl.where(r < 0.0, -r, r)
        rd = tl.floor(ar * 10.0)
        p = tl.where(r < 0.0, -(rd + 1.0), rd) * s
    else:
        # s=10^-RDEC (fp60 pow10, K constexpr), r=p/s, |r|<=1e13, ar*s<=1e14 int64-int range -> exact.
        s = 1.0
        for _ in tl.static_range(0, K):
            s = s * 10.0
        r = p / s
        ar = tl.where(r < 0.0, -r, r)
        rd = tl.floor(ar * s)
        p = tl.where(r < 0.0, -(rd + 1.0), rd) / s
    tl.store(out_ptr + offs, p, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super(ModelNew, self).__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        e = self.power_exponent
        rdec = self.round_decimals
        n = int(x.numel())
        xs = x.contiguous()
        out = torch.empty(xs.shape, dtype=torch.float64, device=x.device)
        if n == 0:
            return out
        bs = 128
        # fixed small grid (no min-of-grid decoy); each program covers offs=pid*BLOCK..(+BLOCK).
        g = min(256, (n + bs - 1) // bs)
        _pow_round_kernel[(g,)](xs, out, n, E=int(e), RDEC=int(rdec), K=max(1, int(abs(int(rdec)))), BLOCK=bs)
        return out
