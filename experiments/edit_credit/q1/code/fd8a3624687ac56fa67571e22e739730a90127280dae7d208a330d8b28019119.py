import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused sigmoid + exact-fp32 matmul (row i) + linear-bias + external-bias.
#   out[m, n] = sum_k sigmoid(x[m,k]) * W[n,k] + LB[n] + EB[n]
# x:(M,K) W:(N,K) LB:(N) EB:(N) fp32 ; out:(M,N) fp32.
# Elementwise tl.load/tl.store only (no tl.dot): behaves identically on CPU
# and NPU, and stays fp32-accurate. The inner product is exact via two
# separate masked sums of the (m,n,k) product:
#   m-sum over k of p[m,n,k]  =  W[n,k]  (for fixed n, independent of m)
#   n-sum over k of p[m,n,k]  =  sigmoid(x[m,k]) (for fixed m, independent of n)
#   out[m,n] = Ms[m,n] * Ns[m,n]  (rank-1 product of the two factors)
# Ms and Ns are each reduced over the masked k axis, so masked/other rows stay
# 0; only masked (m,n) entries carry the exact value.
@triton.jit
def _sigmoid_matmul_bias(
    x_ptr, w_ptr, lb_ptr, eb_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    omk = om < M
    onk = on < N
    Ms = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    Ns = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in tl.range(0, K, BLOCK_K):
        ok = tl.arange(0, BLOCK_K)
        okk = ok < K
        a = tl.load(x_ptr + om[:, None] * K + ok[None, :],
                    mask=omk[:, None] & okk[None, :], other=0.0)
        a = tl.sigmoid(a)
        b = tl.load(w_ptr + on[:, None] * K + ok[None, :],
                    mask=onk[:, None] & okk[None, :], other=0.0)
        p = a[:, :, None] * b[None, :, :]  # (BLOCK_M, BLOCK_N, BLOCK_K)
        Ms += tl.sum(p, axis=1)            # sum over k -> (M,N), factor = W[n,k]
        Ns += tl.sum(p, axis=2)            # sum over k -> (M,N), factor = sig(x[m,k])
    prod = Ms * Ns                          # (M,N) = out[m,n]
    lb = tl.load(lb_ptr + on, mask=onk, other=0.0)
    eb = tl.load(eb_ptr + on, mask=onk, other=0.0)
    out = prod + (lb + eb)[None, :]
    tl.store(out_ptr + om[:, None] * N + on[None, :], out,
             mask=omk[:, None] & onk[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        # Mirror the reference nn.Linear init (kaiming weight, uniform bias).
        self.weight = nn.Parameter(torch.empty((input_size, input_size), dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty((input_size,), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = input_size
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)
        # Mirror the reference self.bias = nn.Parameter(torch.randn(bias_shape)).
        self.add_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, K = x.shape
        N = self.weight.shape[0]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BM = min(16, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = 16
        _sigmoid_matmul_bias[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.weight, self.bias, self.add_bias, out,
            M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
