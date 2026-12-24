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
    # Fixed grid of 256 programs (one dimension).  Each program owns a
    # contiguous band of output channels [n0, n1) and computes the full
    # (B x band) GEMM tile, applying the logical_or mask on the fly.
    #   mask[b,k] = (x[b,k] > 0) | (x[b,k] < 1)
    #   y[b,n]    = sum_k mask[b,k] * w[n,k] + b_lin[n]
    NUM_PROG = tl.num_programs(0)
    pid = tl.program_id(0)

    cdiv = (N + NUM_PROG - 1) // NUM_PROG
    n0 = pid * cdiv
    n1 = tl.minimum(n0 + cdiv, N)

    offs_r = tl.arange(0, BR)
    offs_k = tl.arange(0, BK)

    xb = x_ptr + offs_r[:, None] * K + offs_k[None, :]
    wb = w_ptr + offs_k[:, None]
    ob = out_ptr + offs_r[:, None] * N + n0

    # Loop over the output-channel band in 16-wide slabs to keep the tile small.
    for n_s in range(n0, n1, 16):
        nn_ = n_s + tl.arange(0, 16)
        nmask = nn_ < n1
        acc = tl.zeros([BR, 16], dtype=tl.float32)
        wtile = wb + nn_[:, None] * K
        for k0 in range(0, K, BK):
            kmask = (k0 + offs_k) < K
            xk = tl.load(xb + k0, mask=kmask[None, :], other=0.0)
            m = tl.where((xk > 0.0) | (xk < 1.0), 1.0, 0.0)
            wk = tl.load(wtile + k0, mask=kmask[:, None], other=0.0)
            acc = tl.dot(m, wk, acc)
        res = acc + tl.load(b_ptr + nn_, mask=nmask, other=0.0)[None, :]
        tl.store(ob + (n_s - n0) + tl.arange(0, 16)[None, :], res,
                 mask=(offs_r[:, None] < B) & nmask[None, :])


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
        _logical_or_linear_kernel[(256,)](x32, w, wb, y, B, K, N, BR=32, BK=64)

        Nbias = bpar.numel()
        BN = min(triton.next_power_of_2(Nbias), 1024)
        out = torch.empty((B, N), device=x.device, dtype=torch.float32)
        _add_bias_kernel[(B, triton.cdiv(N, BN))](y, bpar, out, N, Nbias, BN=BN)
        return out
