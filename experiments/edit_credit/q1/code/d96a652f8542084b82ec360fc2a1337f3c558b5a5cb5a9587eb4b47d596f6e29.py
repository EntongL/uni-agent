import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(
    X,
    OUT,
    R,  # rows (B)
    K,  # columns (F * C), reduced dim size
    R2,  # R2 * K = total elements
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    base = X + pid * K
    # Load one row and compute erf elementwise (real erf via libdevice libm op).
    x = tl.load(base + offs, mask=mask, other=0.0)
    e = tl.erf(x.to(tl.float32))
    # erf is monotone increasing with erf(0)=0, so erf(x) > 0 <=> x > 0.
    # Keep the comparison on the float domain (robust for any source dtype).
    nz = tl.where(e > 0.0, 1, 0)
    any_row = tl.max(nz, 0)
    tl.store(OUT + pid, any_row)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        F = x.shape[1]
        C = x.shape[2]
        K = F * C
        out = torch.empty(B, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(max(1, K))
        _erf_any_kernel[(B,)](x, out, B, K, B * K, BLOCK=BLOCK)
        return out
