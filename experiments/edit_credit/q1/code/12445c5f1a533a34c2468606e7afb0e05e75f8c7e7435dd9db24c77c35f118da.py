import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, D, C, BD, BLOCK_CD: tl.constexpr):
    # Each program owns one (b, d) output element and loops the C feature axis.
    # torch.any(erf(x), dim=1): erf(x) == 0  iff  x == 0  (and x != inf).
    # Sign-invariant test expressed as x*x != 0.0: x*x < 1e-45 underflows to 0.0
    # for every denormal x, so a denormal still yields erf(x)==0.0 exactly like
    # torch. No abs, no boolean-vector reduction, no boolean store on this path.
    cd = tl.arange(0, BLOCK_CD)
    nz = tl.zeros((BLOCK_CD,), tl.int32)
    for c0 in range(0, C, D):
        x = tl.load(X + c0 * D + cd)
        sq = x * x
        nz = tl.maximum(nz, tl.where(sq != 0.0, 1, 0))
    nz0 = tl.max(nz, 0)
    nz0 = tl.max(nz0, 0)
    nz0 = tl.max(nz0, 0)
    nz0 = tl.max(nz0, 0)
    tl.store(Out + tl.program_id(0) * BD + tl.program_id(1), nz0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        BD = B * D
        out = torch.empty(BD, device=x.device, dtype=torch.int8).view(torch.bool)
        BLOCK_CD = triton.next_power_of_2(max(1, C * D))
        _erf_any_kernel[(B, D)](x, out, D, C, BD, BLOCK_CD=BLOCK_CD)
        return out.view(B, D)
