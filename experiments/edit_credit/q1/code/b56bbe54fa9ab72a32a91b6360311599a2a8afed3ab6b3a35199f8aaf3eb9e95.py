import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, B, C, D,
                    BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr,
                    BLOCK_D: tl.constexpr, NUM_PROG: tl.constexpr):
    # Fixed 256-program grid; programs stride (b, c) tile ids via tl.num_programs(0).
    # torch.any(erf(x), dim=1): compute y = erf(x) per element, then any over C.
    # Nonzero of erf is the int32 mask (y == 0.0); masked-out loads use other=inf
    # so erf(inf)=1 and they never register as zero. Every reduction is a 2-D int
    # tl.max (vbrc-safe); masked-out entries stay 0 so they never pollute the fold.
    b = tl.arange(0, BLOCK_B)[:, None]
    c = tl.arange(0, BLOCK_C)[None, :]
    d = tl.arange(0, BLOCK_D)[None, :]
    cm = (c < C) & (d < D)
    out = tl.zeros((BLOCK_B, BLOCK_D), tl.int32)
    for t in tl.static_range(NUM_PROG):
        idx = t + NUM_PROG * tl.program_id(0)
        b2 = idx // C
        c2 = (idx % C) * D
        x = tl.load(X + b2 * (C * D) + c2 + d, mask=cm, other=3.4e38)
        v = tl.erf(x)
        m2 = (v == 0.0).to(tl.int32)
        m2 = tl.where(cm, m2, 0)
        for bi in tl.static_range(BLOCK_B):
            out = tl.maximum(out, tl.where((b == bi), m2, 0))
    nz = tl.max(out, 1)
    om = (b < B) & (d < D)
    tl.store(Out + b * D + d, nz, mask=om)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        out = torch.empty(B, D, device=x.device, dtype=torch.bool)
        BB = triton.next_power_of_2(max(1, B))
        CB = triton.next_power_of_2(max(1, C))
        DB = triton.next_power_of_2(max(1, D))
        NUM_PROG = triton.cdiv(B * C, BB * CB)
        _erf_any_kernel[(256,)](x, out, B, C, D,
                                BLOCK_B=BB, BLOCK_C=CB, BLOCK_D=DB, NUM_PROG=NUM_PROG)
        return out
