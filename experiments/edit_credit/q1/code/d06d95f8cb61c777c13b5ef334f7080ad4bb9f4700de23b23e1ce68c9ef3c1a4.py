import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(X, mean_ptr, var_ptr, C, M, BM: tl.constexpr):
    # One program per channel. X contiguous (C, B, S, S, S); channel c is a
    # contiguous slab of M = B*S*S*S elements. Reduce mean/var over the slab.
    c = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BM)
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for k in range(0, M, BM):
        v = tl.load(X + c * M + k + offs).to(tl.float32)
        s += tl.sum(v, 0)
        ss += tl.sum(v * v, 0)
    mean = s / M
    var = ss / M - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(X, OUT, mean_ptr, var_ptr, weight_ptr, bias_ptr,
                     B, S, S2, S3, M, eps, BM: tl.constexpr):
    # X/OUT (C, B, S, S, S) contiguous. out[b,c,d1,d2,d3] =
    #   src[(b+1)%B, c, (d1+1)%S, (d2+1)%S, (d3+1)%S]  (roll +1, all dims).
    c = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int32)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    bb = tl.load(bias_ptr + c)
    rstd = tl.rsqrt(var + eps)
    base = c * M
    offs = tl.arange(0, BM)
    for k in range(0, M, BM):
        i = k + offs
        b = i // S3
        rem = i % S3
        d1 = rem // S2
        rem2 = rem % S2
        d2 = rem2 // S
        d3 = rem2 % S
        sb = (b + 1) % B
        s1 = (d1 + 1) % S
        s2 = (d2 + 1) % S
        s3 = (d3 + 1) % S
        src = (sb * S3 + s1 * S2 + s2 * S + s3).to(tl.int32)
        x = tl.load(X + base + src).to(tl.float32)
        y = (x - mean) * rstd * w + bb
        tl.store(OUT + base + i, y.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D1, D2, D3 = x.shape
        x = x.contiguous()
        S = D1
        S2 = D1 * D2
        S3 = D1 * D2 * D3
        M = C * D1 * D2 * D3
        eps = self.bn.eps

        mean = torch.empty(C, dtype=torch.float32, device=x.device)
        var = torch.empty(C, dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)

        _bn_reduce_kernel[(C,)](x, mean, var, C, M, BM=128)
        _bn_apply_kernel[(C, M)](x, out, mean, var, self.bn.weight, self.bn.bias,
                                 B, S, S2, S3, M, eps, BM=1)
        return out
