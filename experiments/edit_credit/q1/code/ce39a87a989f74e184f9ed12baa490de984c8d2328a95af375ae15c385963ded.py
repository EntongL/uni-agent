import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(X, Out, B, S, F, P: tl.constexpr, BLOCK_S: tl.constexpr):
    # Operator: T = transpose(x, 0, 1)  ->  shape (S, B, F),  T[s,b,f] = x[b,s,f]
    # out = F.normalize(T, p=P, dim=0)  ->  out[s,b,f] = T[s,b,f] / norm(T[:,b,f])
    #   where norm is the Lp norm over the sequence axis s' for fixed (b, f):
    #       nrm[b,f] = ( sum_{s'} |x[b,s',f]|^P )^(1/P)
    #   and out[s,b,f] = x[b,s,f] / nrm[b,f]
    # Each program handles one (b, f) pair: reduce over the whole s axis, then
    # write all S output elements out[s, b, f].
    b = tl.program_id(0)
    f = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # X[b, s, f] layout: X.stride(0)=S*F, X.stride(1)=F, X.stride(2)=1
    # x[b, s, f] = X[b*S*F + s*F + f]
    base = X + b * (S * F) + f
    xs = tl.load(base + offs_s * F, mask=mask_s, other=0.0)

    # Lp norm over the sequence axis (dim=0 of the transposed tensor)
    xs_m = tl.where(mask_s, xs, 0.0)
    xp_abs = tl.abs(xs_m)
    if P == 1.0:
        nrm = tl.sum(xp_abs, 0)
    else:
        xp_pow = tl.exp(P * tl.log(xp_abs + 1e-38))
        nrm = tl.exp(tl.log(tl.sum(xp_pow, 0) + 1e-38) / P)

    # Out[s, b, f] layout: Out.stride(0)=B*F, Out.stride(1)=F, Out.stride(2)=1
    # out[s,b,f] = Out[s*B*F + b*F + f]
    out_base = Out + b * F + f
    out_vals = xs / nrm
    tl.store(out_base + offs_s * (B * F), out_vals, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, F = x.shape
        out = torch.empty((S, B, F), device=x.device, dtype=x.dtype)

        grid = (B, F)
        BLOCK_S = triton.next_power_of_2(max(1, S))
        _transpose_normalize_kernel[grid](x, out, B, S, F, P=float(self.p), BLOCK_S=BLOCK_S)
        return out
