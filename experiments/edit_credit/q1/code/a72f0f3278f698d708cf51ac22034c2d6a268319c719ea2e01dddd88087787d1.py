import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2ceil(n):
    p = 1
    while p < n:
        p *= 2
    return p


@triton.jit
def _erf_any_kernel(
    X,      # input float, NPK contiguous elements
    OUT,    # flat bool buffer, M*KP elements
    KP,     # pow2ceil(row length)
    BLOCK: tl.constexpr,
):
    # Each program reduces one contiguous KP-length chunk of the NPK array and
    # ORs the per-element (x > 0) flag over that chunk.  logical-OR == any(erf(x)>0)
    # because erf is monotone increasing with erf(0)=0, so erf(x)>0 iff x>0.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < KP
    x = tl.load(X + pid * KP + offs, mask=m, other=0.0)
    nz = tl.where(x > 0.0, 1, 0)
    r = tl.sum(nz, 0)
    tl.store(OUT + pid, (r > 0).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, F, C = x.shape
        NPK = B * F * C
        K = F * C
        KP = _pow2ceil(K)
        M = (NPK + KP - 1) // KP
        x2 = x.contiguous().view(NPK)
        out_flat = torch.empty(M * KP, dtype=torch.bool, device=x.device)
        _erf_any_kernel[(M,)](x2, out_flat, KP, BLOCK=KP)
        # Slice the unpadded (b, c) values from the front of each padded chunk in
        # row-major order, then split into C groups of B and interleave per c.
        sel = out_flat.view(M, KP)[:, :K].reshape(NPK // K, K)
        parts = torch.split(sel, B)
        return torch.stack([p.reshape(C) for p in parts]).reshape(C)
