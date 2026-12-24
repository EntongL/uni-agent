import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_kernel(x_ptr, out_ptr, R, C, K, S, NT,
                   BK: tl.constexpr, BR: tl.constexpr):
    # out[j] = sin(sqrt(sample_variance of { x[j*S + k] for k in 0..K-1 }))
    pid = tl.program_id(0)
    j0 = pid * BK + tl.arange(0, BK)
    acc_s = tl.zeros((BK,), tl.float32)
    acc_q = tl.zeros((BK,), tl.float32)
    for t in range(NT):
        k0 = t * BR + tl.arange(0, BR)
        base = x_ptr + (k0[:, None] * S + j0[None, :])
        a = tl.load(base, other=0.0)
        acc_s += tl.sum(a, 0)
        acc_q += tl.sum(a * a, 0)
    mean = acc_s / K
    e2 = acc_q / K
    var = e2 - mean * mean
    if K > 1:
        var = (K * var) / (K - 1)
    var = tl.maximum(var, 0.0)
    st = tl.sqrt(var)
    tl.store(out_ptr + j0, tl.sin(st))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        orig_dtype = x.dtype
        f32 = x.to(torch.float32)
        R, C = f32.shape
        dev = x.device
        BK = 32
        BR = 64

        if dim == 0:
            # x[j*S + k] = f32[k, j]; S=R, K=C
            K = C
            S = R
            NT = (R + BR - 1) // BR
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            _stdsin_kernel[(C // BK,)](f32, out, R, C, K, S, NT, BK=BK, BR=BR)
            return out.to(orig_dtype)

        # dim == 1: x[j*S + k] = f32[j, k]; S=C, K=R
        K = R
        S = C
        NT = (C + BR - 1) // BR
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        _stdsin_kernel[(R // BK,)](f32, out, R, C, K, S, NT, BK=BK, BR=BR)
        return out.to(orig_dtype)
