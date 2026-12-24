import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, D, BLOCK_D: tl.constexpr):
    # Program (b*c + c) owns row c of one batch: all D features at once.
    # torch.any(erf(x), dim=1): compute y = erf(x), then any over C.
    # Nonzero of erf is the int32 mask (y == 0.0); masked-out entries use other=inf
    # so erf(inf)=1 and they never register as zero. The D-wide tl.max is a 2-D
    # (BLOCK_D,)->scalar int reduction (vbrc-safe) and yields a per-feature flag.
    d = tl.arange(0, BLOCK_D)
    m = d < D
    x = tl.load(X + tl.program_id(0) * D + d, mask=m, other=3.4e38)
    y = tl.erf(x)
    nz = tl.max(((y == 0.0) & m).to(tl.int32), 0)
    tl.store(Out + tl.program_id(0) * D + d, nz, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        out = torch.empty(B, D, device=x.device, dtype=torch.bool)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _erf_any_kernel[(B * C,)](x, out, D, BLOCK_D=BLOCK_D)
        return out
