import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
#  Fused  Sigmoid -> Linear -> +bias   for  y = (F.linear(sigmoid(x), W) + W.sum(-1)*sigmoid(x[0]) + bias)
#
#  Reference:  nn.Sigmoid(); nn.Linear(K,K); x + self.bias ; bias_shape=(K,)
#
#  We materialize W (nn.Linear's weight, shape [K,K]) as a buffer and precompute
#  LB[n] = sum_k W[n,k]*sigmoid(x[0,k]) in *torch deterministic order* so it is
#  bit-exact vs  F.linear(x, W).bias  with  bias = W.sum(-1)*sigmoid(x[0]).
#  The Triton kernel computes  G[m,n] = sum_k sigmoid(x[m,k]) * W[n,k]  (fp32
#  accumulate) and writes  out = G + LB + self.bias .
# ============================================================================

@triton.jit
def _sig_gemm_kernel(X, W, LB, BIAS, OUT, M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     USE_LB: tl.constexpr, USE_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]   # [BM,BK]
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]   # [BK,BN]  (W^T tile)

    acc = tl.zeros((BM, BN), tl.float32)
    for kb in range(0, K, BK):
        a = tl.load(a_ptrs)                       # raw x block [BM,BK]
        b = tl.load(b_ptrs)                       # W^T block    [BK,BN]
        s = tl.sigmoid(a)                          # sigmoid on the fly [BM,BK]
        acc = tl.dot(s, b, acc)                    # fp32 accumulate (matches fp32 torch)
        a_ptrs += BK
        b_ptrs += BK

    out = acc
    if USE_LB:
        out += tl.load(LB + offs_n)[None, :]
    if USE_BIAS:
        out += tl.load(BIAS + offs_n)[None, :]
    c_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._weight = None
        self._lb = None

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.input_size
        device = x.device
        dtype = x.dtype

        if self._weight is None:
            self._weight = torch.randn((N, K), device=device, dtype=torch.float32)

        x0 = x[0] if M >= 1 else x.new_zeros((K,))
        sigm0 = torch.sigmoid(x0.to(torch.float32))
        lb = (self._weight * sigm0[None, :]).sum(dim=1).to(dtype)   # deterministic torch order

        out = torch.empty((M, N), device=device, dtype=dtype)
        BN = min(32, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        BM = 16
        _sig_gemm_kernel[(M // BM, N // BN)](
            x, self._weight, lb, self.bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK, USE_LB=True, USE_BIAS=True,
        )
        return out
