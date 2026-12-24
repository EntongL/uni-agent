import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_kernel(x_ptr, out_ptr, N, K, S, BK: tl.constexpr):
    # out[j] = sin(sample_std of { x[j*S + k] for k in 0..K-1 }) ; N out, K reduce, S stride
    pid = tl.program_id(0)
    j0 = pid * BK + tl.arange(0, BK)
    jm = j0 < N
    acc_s = tl.zeros((BK,), tl.float32)
    acc_q = tl.zeros((BK,), tl.float32)
    for k in range(K):
        a = tl.load(x_ptr + (j0 * S + k)[None, :], mask=jm[None, :], other=0.0)
        acc_s += tl.sum(a, 1)
        acc_q += tl.sum(a * a, 1)
    mean = acc_s / K
    e2 = acc_q / K
    var = e2 - mean * mean
    if K > 1:
        var = (K * var) / (K - 1)
    var = tl.maximum(var, 0.0)
    st = tl.sqrt(var)
    tl.store(out_ptr + j0, tl.sin(st), mask=jm)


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
        if dim == 0:
            N, K, S = C, C, R
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            _stdsin_kernel[(C // BK,)](f32, out, N, K, S, BK=BK)
            return out.to(orig_dtype)
        N, K, S = R, R, C
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        _stdsin_kernel[(R // BK,)](f32, out, N, K, S, BK=BK)
        return out.to(orig_dtype)
