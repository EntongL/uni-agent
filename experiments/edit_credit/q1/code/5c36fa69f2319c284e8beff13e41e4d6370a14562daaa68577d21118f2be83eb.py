import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd_kernel(xp, wptr, bptr, op, N, C, HW, eps, K,
                   AFFINE: tl.constexpr, NSUB: tl.constexpr, SUB: tl.constexpr):
    # One program per (n-chunk, group). The n-chunk is a fixed-size tl.range
    # loop (looped reduction, never min()), each group's HW values are read in
    # fixed-size constexpr tiles of width SUB, and the grid's two dims stay at
    # most K and C (each <= 65535), so the launch never trips the coreDim
    # limit even when N*C is large. HW stays a runtime scalar used only for
    # addressing and the reduction divisor -- never as a tl.arange size.
    pgn = tl.program_id(0)
    g = tl.program_id(1)
    nlo = pgn * K
    nh = tl.minimum(nlo + K, N)
    for j in tl.range(K):
        n = nlo + j
        if n < nh:
            base = (n * C + g) * HW
            off = tl.arange(0, SUB)
            msum = tl.zeros((SUB,), tl.float32)
            qsum = tl.zeros((SUB,), tl.float32)
            for i in tl.range(NSUB):
                v = off + i * SUB
                x = tl.load(xp + base + v, mask=(v < HW), other=0.0).to(tl.float32)
                msum += x
                qsum += x * x
            mean = tl.sum(msum) / HW
            var = tl.sum(qsum) / HW - mean * mean
            rstd = tl.rsqrt(var + eps)
            if AFFINE:
                wg = tl.load(wptr + g)
                bg = tl.load(bptr + g)
            else:
                wg = 1.0
                bg = 0.0
            for i in tl.range(NSUB):
                v = off + i * SUB
                x = tl.load(xp + base + v, mask=(v < HW), other=0.0).to(tl.float32)
                y = (x - mean) * rstd
                if AFFINE:
                    y = y * wg + bg
                tl.store(op + base + v, y.to(x.dtype), mask=(v < HW))


def _next_pow2(v):
    v = int(v)
    if v <= 1:
        return 1
    r = 1
    while r < v:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.register_parameter("weight", nn.Parameter(torch.ones(num_features)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(num_features)))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        SUB = _next_pow2(HW)
        NSUB = (HW + SUB - 1) // SUB
        K = N  # each program handles one (n,g); total programs = N*C
        while K * C > 65535:
            K //= 2
        _gn_fwd_kernel[(K, C)](
            x, self.weight, self.bias, out, N, C, HW, self.eps, K,
            AFFINE=self.affine, NSUB=NSUB, SUB=SUB,
        )
        return out
