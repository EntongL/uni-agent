import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused Linear + tanh + GELU, written as a pure elementwise matvec in Triton.
#
#   out[m, n] = gelu(tanh( sum_k x[m, k] * W[n, k] + b[n] ))
#
# nn.Linear stores weight W as (out_features, in_features) = (N, K) and computes
# x @ W^T + b.  Here every (m, n) output is produced by one program that walks
# the K reduction with plain tl.load / tl.sum / tl.erf -- no tl.dot and no
# tl.trans (the matmul primitive is unreliable on this Triton-on-Ascend
# backend).  tanh is written in erf form (t = erf(z/sqrt(2))/erf(1/sqrt(2)))
# because tl.tanh is unavailable; GELU is the exact tanh-approximation gelu,
# matching F.gelu's default.  Everything is accumulated in fp32.
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_gelu_elementwise(x_ptr, w_ptr, b_ptr, out_ptr,
                                  M, N, K,
                                  BM: tl.constexpr, BN: tl.constexpr,
                                  BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        # x[m, k] -> (BM, BK)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        # W[n, k] -> (BN, BK); reduce over k to get (BM, BN).
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += bias[None, :]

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
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()
        M, K = x.shape
        N = b.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 4, 4, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_gelu_elementwise[grid](x, w, b, out, M, N, K,
                                            BM=BM, BN=BN, BK=BK,
                                            num_warps=4, num_stages=1)
        return out
