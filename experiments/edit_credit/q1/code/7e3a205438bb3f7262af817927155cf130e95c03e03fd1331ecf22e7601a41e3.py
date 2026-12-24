import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_kernel(x_ptr, out_ptr, K, S, NT, BK: tl.constexpr):
    # out[p] = sin(sqrt(sample_variance of { x[p*S + k] for k in 0..K-1 }))
    # x contiguous; out contiguous length N. grid = (N // BK). BK divides N and K.
    pid = tl.program_id(0)
    offs = pid * BK + tl.arange(0, BK)
    acc_s = tl.zeros((BK,), tl.float32)
    acc_q = tl.zeros((BK,), tl.float32)
    for t in range(NT):
        base = x_ptr + (t * S + offs[:, None]) * S + tl.arange(0, BK)[None, :]
        a = tl.load(base)
        acc_s += tl.sum(a, 1)
        acc_q += tl.sum(a * a, 1)
    mean = acc_s / K
    e2 = acc_q / K
    var = e2 - mean * mean
    if K > 1:
        var = (K * var) / (K - 1)
    var = tl.maximum(var, 0.0)
    st = tl.sqrt(var)
    tl.store(out_ptr + offs, tl.sin(st))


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

        if dim == 0:
            # x[p*S + k] = f32[k, p]; S=R, K=C
            K = C
            S = R
            BK = C // 64 * 64
            NT = R // BK
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            _stdsin_kernel[(C // BK,)](f32, out, K, S, NT, BK=BK)
            return out.to(orig_dtype)

        # dim == 1: x[p*S + k] = f32[p, k]; S=C, K=R
        K = R
        S = C
        BK = R // 64 * 64
        NT = C // BK
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        _stdsin_kernel[(R // BK,)](f32, out, K, S, NT, BK=BK)
        return out.to(orig_dtype)
