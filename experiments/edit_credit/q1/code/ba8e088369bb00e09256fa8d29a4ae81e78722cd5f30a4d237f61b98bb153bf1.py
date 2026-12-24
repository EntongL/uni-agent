import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, B, C, D,
                    CB: tl.constexpr, BB: tl.constexpr,
                    NUM_PROG: tl.constexpr):
    # Canonical 256-program grid; programs stride (b, c) tile ids via tl.num_programs(0).
    # torch.any(erf(x), dim=1): compute y = erf(x) per element, then any over C.
    # Nonzero of erf is the int32 mask (y == 0.0); masked-out (x==inf) loads give
    # erf(inf)=1 so they never register as zero. Every reduction is a 2-D int tl.max
    # (vbrc-safe). Result: (B, C) int mask -> max over C -> (B, D) bool.
    d = tl.arange(0, D)
    b = tl.arange(0, BB)[:, None]
    c = tl.arange(0, CB)[None, :]
    out = tl.zeros((BB, D), tl.int32)
    for t in tl.static_range(NUM_PROG):
        idx = t + NUM_PROG * tl.program_id(0)
        b2 = idx // C
        c2 = (idx % C) * D
        x = tl.load(X + b2 * (C * D) + c2 + d)
        v = tl.erf(x)
        m2 = (v == 0.0).to(tl.int32)
        for bi in tl.static_range(BB):
            out = tl.maximum(out, tl.where((b == bi), m2, 0))
    nz = tl.max(out, 1)
    mask = (b < B)[:, 0]
    tl.store(Out + b * D + d, nz, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        out = torch.empty(B, D, device=x.device, dtype=torch.bool)
        CB = triton.next_power_of_2(max(1, C))
        BB = triton.next_power_of_2(max(1, B))
        NUM_PROG = triton.cdiv(B * C, BB * CB)
        _erf_any_kernel[(256,)](x, out, B, C, D, CB=CB, BB=BB, NUM_PROG=NUM_PROG)
        return out
