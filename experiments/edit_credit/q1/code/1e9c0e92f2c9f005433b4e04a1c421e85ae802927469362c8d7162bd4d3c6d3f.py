import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused row-major Linear + tanh + GELU.
#
#   out[m, n] = gelu(tanh( sum_k x[m, k] * W[n, k] + b[n] ))
#
# nn.Linear stores weight W as (out_features, in_features) = (N, K) and
# computes x @ W^T + b.  The weight is transposed once to Wt = W^T (K, N) so
# that a (BK, BN) tile Wt[k, n] is directly the matmul B operand -- no
# in-kernel transpose is needed (tl.trans is unreliable on this backend).
# The x tile is (BM, BK).  The dot accumulates in fp32 and the epilogue is
# fused in fp32.  tanh is written in erf form
# (t = erf(z/sqrt(2)) / erf(1/sqrt(2))) because tl.tanh is unavailable here;
# GELU is the exact tanh-approximation gelu, matching F.gelu's default.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_gelu_kernel(x_ptr, wt_ptr, b_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # wt is (K, N); we need the (BK, BN) tile wt[k, n].
    w_ptrs = wt_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]

    sh = 0.7071067811865475
    shc = tl.erf(sh)
    t = tl.erf(acc * sh) / shc
    acc = t * 0.5 * (1.0 + tl.erf(t * sh))

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        x = x.contiguous()
        wt = self.linear.weight.t().contiguous()   # (K, N)
        b = self.linear.bias.contiguous()
        M, K = x.shape
        N = b.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 32, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_kernel[grid](x, wt, b, out, M, N, K,
                                       BM=BM, BN=BN, BK=BK,
                                       num_warps=4, num_stages=2)
        return out
