import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, C, D,
                    CB: tl.constexpr, BB: tl.constexpr,
                    NUM_PROG: tl.constexpr):
    # Fixed 256-program grid; programs stride (b, c) tile ids via tl.num_programs(0).
    # torch.any(erf(x), dim=1): erf(x)==0 iff x==0 (and x!=inf); a denormal x
    # underflows to 0.0 through the float compare, matching torch's erf.
    # Nonzero is a direct int32 mask (x != 0.0); every reduction is a 2-D int
    # tl.max (vbrc-safe). Result is a (B, C) int mask -> max over C -> (B, D) bool.
    d = tl.arange(0, D)
    b = tl.arange(0, BB)[:, None]
    c = tl.arange(0, CB)[None, :]
    out = tl.zeros((BB, D), tl.int32)
    for t in tl.static_range(NUM_PROG):
        idx = t + NUM_PROG * tl.program_id(0)
        b2 = idx // C
        c2 = (idx % C) * D
        x = tl.load(X + b2 * (C * D) + c2 + d)
        m2 = (x != 0.0).to(tl.int32)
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
        _erf_any_kernel[(256,)](x, out, C, D, CB=CB, BB=BB, NUM_PROG=NUM_PROG)
        return out
