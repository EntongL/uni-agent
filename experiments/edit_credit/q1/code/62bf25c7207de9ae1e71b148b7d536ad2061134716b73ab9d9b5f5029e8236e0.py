import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(X, Out, B, S, F, p, BLOCK_B: tl.constexpr):
    # Each program handles one (s, f) output column over the whole batch dim b.
    s = tl.program_id(0)
    f = tl.program_id(1)

    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < B

    # X[b, s, f] layout: X.stride(0)=S*F, X.stride(1)=F, X.stride(2)=1
    # gather the b-th batch element for fixed (s, f)
    base = X + s * F + f  # X[b, s, f] = X[b*S*F + s*F + f]
    xb = tl.load(base + offs_b * (S * F), mask=mask_b, other=0.0)

    # Lp norm over the batch axis (dim=0 of transposed tensor)
    xp = tl.where(mask_b, xb, 0.0)
    if p == 1.0:
        nrm = tl.sum(tl.abs(xp), 0)
    else:
        xp_abs = tl.abs(xp)
        xp_pow = tl.exp(p * tl.log(xp_abs + 1e-38))
        nrm = tl.exp(tl.log(tl.sum(xp_pow, 0) + 1e-38) / p)

    # Out[s, b, f] layout: Out.stride(0)=B*F, Out.stride(1)=F, Out.stride(2)=1
    out_base = Out + s * (B * F) + f
    out_vals = xb / nrm
    tl.store(out_base + offs_b * F, out_vals, mask=mask_b)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, F = x.shape
        out = torch.empty((S, B, F), device=x.device, dtype=x.dtype)

        grid = (S, F)
        BLOCK_B = triton.next_power_of_2(max(1, B))
        _transpose_normalize_kernel[grid](x, out, B, S, F, float(self.p), BLOCK_B=BLOCK_B)
        return out
