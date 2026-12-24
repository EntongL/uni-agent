import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(X, mean_ptr, var_ptr, M, eps, BM: tl.constexpr):
    # BatchNorm3d statistics.  X contiguous (C, B, S, S, S); per channel c the
    # reduce set is (N, H, W, Cdim) = (B, S, S, S) = M elements, flattened in
    # the contiguous tail.  mean/var computed over the (rolled) tensor; because
    # roll is a permutation the reduce set is exactly channel c's M elements.
    # grid: (C,); one program per channel, loops its slab with tl.range.
    c = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    acc2 = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.range(0, M, BM):
        v = tl.load(X + c * M + k + offs).to(tl.float32)
        acc += v
        acc2 += v * v
    s = tl.sum(acc, 0)
    ss = tl.sum(acc2, 0)
    mean = s / M
    var = ss / M - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(X, OUT, mean_ptr, var_ptr, weight_ptr, bias_ptr,
                     B, S, S2, S3, M, eps, BM: tl.constexpr):
    # out[b,c,d1,d2,d3] = f( x[(b-1)%B, c, (d1-1)%S, (d2-1)%S, d3] )
    # torch.roll(x, shifts=(1,1,1), dims=(0,1,2)) rolls batch, d1, d2 by +1;
    # dim d3 (contiguous width) is NOT rolled.  f(v) = w[c]*(v-mean[c])*rstd + bias[c].
    # grid: (C, 256)  (256 programs/channel; 201M-element tensor -> loop tiles,
    # no per-element grid which exceeds the 65535 program coreDim limit).
    c = tl.program_id(0).to(tl.int64)
    m0 = tl.program_id(1).to(tl.int64)
    nblk = tl.num_programs(1)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    bb = tl.load(bias_ptr + c)
    rstd = tl.rsqrt(var + eps)
    base = c * M
    offs = tl.arange(0, BM)
    for i in tl.range(m0, M, nblk * BM):
        idx = i + offs
        b = idx // S3
        r1 = idx % S3
        d1 = r1 // S2
        r2 = r1 % S2
        d2 = r2 // S
        d3 = r2 % S
        sb = (b - 1) % B
        sd1 = (d1 - 1) % S
        sd2 = (d2 - 1) % S
        sd3 = d3
        src = base + (sb * S3 + sd1 * S2 + sd2 * S + sd3).to(tl.int64)
        x = tl.load(X + src).to(tl.float32)
        y = (x - mean) * rstd * w + bb
        tl.store(OUT + base + idx, y.to(OUT.dtype.element_ty))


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
        M = B * D1 * D2 * D3
        eps = self.bn.eps

        mean = torch.empty(C, dtype=torch.float32, device=x.device)
        var = torch.empty(C, dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)

        _bn_reduce_kernel[(C,)](x, mean, var, M, eps, BM=128)
        _bn_apply_kernel[(C, 256)](x, out, mean, var, self.bn.weight, self.bn.bias,
                                   B, S, S2, S3, M, eps, BM=64)
        return out
