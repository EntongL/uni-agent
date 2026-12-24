import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_linear_kernel(
    x_ptr,            # (B, K) float32 input
    w_ptr,            # (N, K) float32 linear weight
    b_ptr,            # (N,) float32 linear bias
    out_ptr,          # (B, N) float32 output
    B,                # batch (rows)
    K,                # in_features
    N,                # out_features
    BR: tl.constexpr,
    BK: tl.constexpr,
):
    # Fixed grid of 256 programs.  Each program owns a contiguous chunk of
    # (B*N) output elements (a row-major band) and loops over its elements in
    # BR-sized tiles, then over K in BK-sized tiles with tl.num_programs(0).
    NUM_PROG = tl.num_programs(0)
    pid = tl.program_id(0)

    total = B * N
    chunk = (total + NUM_PROG - 1) // NUM_PROG
    lo = pid * chunk
    hi = tl.minimum(lo + chunk, total)

    r = tl.arange(0, BR)
    for e0 in range(lo, hi, BR):
        e = e0 + r
        valid = e < hi
        b = e // N
        n = e % N
        xb = x_ptr + b * K
        acc = tl.zeros([BR], dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            kmask = k < K
            xk = tl.load(xb + k, mask=kmask, other=0.0)
            m = tl.where((xk > 0.0) | (xk < 1.0), 1.0, 0.0)
            wk = tl.load(w_ptr + n * K + k, mask=kmask, other=0.0)
            acc += tl.sum(m * wk[:, None], axis=1)
        res = acc + tl.load(b_ptr + n)
        tl.store(out_ptr + e, res, mask=valid)


@triton.jit
def _add_bias_kernel(
    y_ptr,        # (B, N) float32
    bias_ptr,     # (N,) float32
    out_ptr,      # (B, N) float32
    N,
    BIAS_N,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    n0 = tl.program_id(1)
    n = n0 + tl.arange(0, BN)
    y = tl.load(y_ptr + b * N + n)
    bb = tl.load(bias_ptr + (n % BIAS_N))
    tl.store(out_ptr + b * N + n, y + bb)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, K = x.shape
        N = self.out_features
        x32 = x.contiguous().float()
        w = self.linear.weight.contiguous().float()
        wb = self.linear.bias.contiguous().float()
        bpar = self.bias.contiguous().float()

        y = torch.empty((B, N), device=x.device, dtype=torch.float32)
        _logical_or_linear_kernel[(256,)](x32, w, wb, y, B, K, N, BR=8, BK=64)

        Nbias = bpar.numel()
        BN = min(triton.next_power_of_2(Nbias), 1024)
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        _add_bias_kernel[(B, triton.cdiv(N, BN))](y, bpar, out, N, Nbias, BN=BN)
        return out
