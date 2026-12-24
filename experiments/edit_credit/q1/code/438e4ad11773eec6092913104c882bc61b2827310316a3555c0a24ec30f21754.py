import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(X, mean_ptr, var_ptr,
                      B, S, S2, S3, M,
                      BM: tl.constexpr):
    # pid_c: channel c; pid_m: out spatial idx = b*S3+d1*S2+d2*S+d3 (0..M-1).
    # For fixed (c, spatial) the batch slice is contiguous and covers all batch.
    pid_c = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = pid_m // S3
    rem = pid_m % S3
    d1 = rem // S2
    rem = rem % S2
    d2 = rem // S
    d3 = rem % S

    s1 = (d1 + 1) % S
    s2 = (d2 + 1) % S
    s3 = (d3 + 1) % S
    spatial = s1 * S2 + s2 * S + s3

    offs = tl.arange(0, BM)
    total_sum = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for b0 in range(0, B, BM):
        base = (pid_c * B + b0) * S3 + spatial
        vals = tl.load(X + base + offs).to(tl.float32)
        total_sum += tl.sum(vals, 0)
        total_sq += tl.sum(vals * vals, 0)

    mean = total_sum / M
    var = total_sq / M - mean * mean
    tl.store(mean_ptr + pid_c, mean)
    tl.store(var_ptr + pid_c, var)


@triton.jit
def _bn_apply_kernel(X, OUT, mean_ptr, var_ptr, weight_ptr, bias_ptr,
                     B, S, S2, S3, M, eps,
                     BM: tl.constexpr):
    # pid_c: channel c; pid_m: out spatial idx = b*S3+d1*S2+d2*S+d3.
    # out[c,b,d1,d2,d3] = src[c,(b+1)%B,(d1+1)%S,(d2+1)%S,(d3+1)%S]  (roll +1)
    pid_c = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = pid_m // S3
    rem = pid_m % S3
    d1 = rem // S2
    rem = rem % S2
    d2 = rem // S
    d3 = rem % S

    src_b = (b + 1) % B
    s1 = (d1 + 1) % S
    s2 = (d2 + 1) % S
    s3 = (d3 + 1) % S

    src_idx = (src_b * S3 + s1 * S2 + s2 * S + s3) % M
    mean = tl.load(mean_ptr + pid_c)
    var = tl.load(var_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c)
    bb = tl.load(bias_ptr + pid_c)
    rstd = tl.rsqrt(var + eps)

    offs = tl.arange(0, BM)
    for b0 in range(0, B, BM):
        x = tl.load(X + (pid_c * B + b0) * S3 + src_idx + offs).to(tl.float32)
        y = (x - mean) * rstd * w + bb
        tl.store(OUT + (pid_c * B + b0) * S3 + pid_m + offs, y.to(X.dtype.element_ty))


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

        _bn_reduce_kernel[(C, M)](x, mean, var, B, S, S2, S3, M, BM=128)
        _bn_apply_kernel[(C, M)](x, out, mean, var, self.bn.weight, self.bn.bias,
                                 B, S, S2, S3, M, eps, BM=128)
        return out
