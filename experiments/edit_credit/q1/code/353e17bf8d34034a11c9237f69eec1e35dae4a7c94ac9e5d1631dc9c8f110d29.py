import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fused(X1, X2, Out, W1, B1, W2, B2, Bsz, N, C1, C2, Ctot, BLOCK: tl.constexpr):
    # grid: (C1 + C2,)
    c = tl.program_id(0)
    is_x1 = c < C1
    ch = tl.where(is_x1, c, c - C1)
    Cin = tl.where(is_x1, C1, C2)
    out_c = c

    # Pass 1: compute mean and var
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for b in range(0, Bsz):
        base = b * Cin * N + ch * N
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < N
            if is_x1:
                v = tl.load(X1 + base + idx, mask=m, other=0.0).to(tl.float32)
            else:
                v = tl.load(X2 + base + idx, mask=m, other=0.0).to(tl.float32)
            total += tl.sum(v)
            sq += tl.sum(v * v)
    total_n = Bsz * N
    mean = total / total_n
    var = sq / total_n - mean * mean
    rstd = tl.rsqrt(var + 1e-5)
    if is_x1:
        wt = tl.load(W1 + ch)
        bt = tl.load(B1 + ch)
    else:
        wt = tl.load(W2 + ch)
        bt = tl.load(B2 + ch)

    # Pass 2: normalize and store
    for b in range(0, Bsz):
        base = b * Cin * N + ch * N
        out_base = b * Ctot * N + out_c * N
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < N
            if is_x1:
                v = tl.load(X1 + base + idx, mask=m, other=0.0).to(tl.float32)
            else:
                v = tl.load(X2 + base + idx, mask=m, other=0.0).to(tl.float32)
            y = (v - mean) * rstd * wt + bt
            tl.store(Out + out_base + idx, y.to(Out.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.c1 = num_features1
        self.c2 = num_features2
        self.w1 = nn.Parameter(torch.ones(num_features1))
        self.b1 = nn.Parameter(torch.zeros(num_features1))
        self.w2 = nn.Parameter(torch.ones(num_features2))
        self.b2 = nn.Parameter(torch.zeros(num_features2))

    def forward(self, x1, x2):
        c1 = self.c1
        c2 = self.c2
        B, _, H, W = x1.shape
        N = H * W
        dev = x1.device
        c_total = c1 + c2

        out = torch.empty((B, c_total, H, W), device=dev, dtype=x1.dtype)

        BLOCK = 256
        _bn_fused[(c1 + c2,)](
            x1, x2, out, self.w1, self.b1, self.w2, self.b2,
            B, N, c1, c2, c_total, BLOCK=BLOCK)
        return out
