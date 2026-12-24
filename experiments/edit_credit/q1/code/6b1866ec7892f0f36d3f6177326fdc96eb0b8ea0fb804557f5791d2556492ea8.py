import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_kernel(x_ptr, out_ptr, N, K, S, R, C, BK: tl.constexpr):
    pid = tl.program_id(0)
    j0 = pid * BK + tl.arange(0, BK)
    r0 = tl.arange(0, BK)
    mm = (r0 < K)[:, None] & (j0 < N)[None, :]
    base = x_ptr + (r0[:, None] * S + j0[None, :])
    a = tl.load(base, mask=mm, other=0.0)
    acc_s = tl.sum(a, 0)
    acc_q = tl.sum(a * a, 0)
    mean = acc_s / K
    e2 = acc_q / K
    var = e2 - mean * mean
    if K > 1:
        var = (K * var) / (K - 1)
    var = tl.maximum(var, 0.0)
    st = tl.sqrt(var)
    tl.store(out_ptr + j0, tl.sin(st), mask=(j0 < N))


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
        N = C if dim == 0 else R
        if dim == 0:
            K = C
            S = R
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            _stdsin_kernel[(C // BK,)](f32, out, C, C, R, R, C, BK=BK)
            return out.to(orig_dtype)
        K = R
        S = C
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        _stdsin_kernel[(R // BK,)](f32, out, R, R, C, R, C, BK=BK)
        return out.to(orig_dtype)
