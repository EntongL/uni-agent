import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, D, BLOCK_D: tl.constexpr):
    # Program (b*c + c) owns row c of a single batch: all D features at once.
    # torch.any(erf(x), dim=1): erf(x)==0 iff x==0 (and x!=inf); denormal x
    # underflows to 0.0 through the float compare, matching torch's erf.
    # Nonzero is a direct int32 mask (x != 0.0); the D-wide tl.max is a 2-D
    # (BLOCK_D,)->scalar int reduction (vbrc-safe) and yields a per-feature bool.
    d = tl.arange(0, BLOCK_D)
    x = tl.load(X + tl.program_id(0) * D + d)
    nz = tl.max((x != 0.0).to(tl.int32), 0)
    tl.store(Out + tl.program_id(0) * D + d, nz)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        BD = B * D
        out = torch.empty(BD, device=x.device, dtype=torch.int8).view(torch.bool)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _erf_any_kernel[(B * C,)](x, out, D, BLOCK_D=BLOCK_D)
        return out.view(B, D)
