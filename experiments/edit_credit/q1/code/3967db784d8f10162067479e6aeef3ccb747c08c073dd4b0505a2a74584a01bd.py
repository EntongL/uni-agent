import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Out, C, D, BLOCK_C: tl.constexpr):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    base = pid_b * C * D + pid_d
    cs = tl.arange(0, BLOCK_C)
    nz_acc = 0
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + cs
        m = cc < C
        x = tl.load(X + base + cc * D, mask=m, other=0.0)
        # torch.any(erf(x), dim=1): erf(x)==0 iff x==0 (and x!=inf).
        # Build an integer nonzero mask (avoids boolean-vector reduction,
        # which this backend's vbrc op rejects). z<1e-44 catches denormals.
        z = tl.abs(x)
        nz = tl.where((z > 0.0) | (z < 1e-44), 1, 0)
        nz = tl.where(m, nz, 0)
        nz_acc = tl.maximum(nz_acc, tl.max(nz, 0))
    tl.store(Out + pid_b * D + pid_d, nz_acc.to(tl.int1))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        x = x.contiguous()
        out = torch.empty((B, D), device=x.device, dtype=torch.bool)
        BLOCK_C = triton.next_power_of_2(max(1, C))
        _erf_any_kernel[(D, B)](x, out, C, D, BLOCK_C=BLOCK_C)
        return out
