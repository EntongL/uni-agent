import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_kernel(x_ptr, out_ptr, R, C, K, S, NT, BK: tl.constexpr):
    pid = tl.program_id(0)
    c0 = pid * BK + tl.arange(0, BK)
    acc_s = tl.zeros((BK,), tl.float32)
    acc_q = tl.zeros((BK,), tl.float32)
    for t in range(NT):
        j0 = t * BK + tl.arange(0, BK)
        base = x_ptr + (c0[:, None] + t * S) * K + j0[None, :]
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
    tl.store(out_ptr + c0, tl.sin(st))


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
            # reduce over rows (K=R), output C; stride K=C, tile rows within a column
            K = R
            S = C
            NT = (R + 15) // 16
            BK = (C + 63) // 64 * 64
            out = torch.empty((C,), dtype=torch.float32, device=dev)
            _stdsin_kernel[(C // BK,)](f32, out, R, C, K, S, NT, BK=BK)
            return out.to(orig_dtype)

        # dim == 1: reduce over cols (K=C), output R; stride K=R, tile cols within a row
        K = C
        S = R
        NT = (C + 15) // 16
        BK = (R + 63) // 64 * 64
        out = torch.empty((R,), dtype=torch.float32, device=dev)
        _stdsin_kernel[(R // BK,)](f32, out, R, C, K, S, NT, BK=BK)
        return out.to(orig_dtype)
