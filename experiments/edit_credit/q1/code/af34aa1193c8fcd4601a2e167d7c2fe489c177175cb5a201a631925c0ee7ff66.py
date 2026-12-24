import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused op for this episode's reference:
#   out[m, n] = sum_k sigmoid(x[m, k]) * W[n, k] + b[n] + bias[n]
#
# K = input_size (a power of two). We contract over the full K axis inside a
# single program using a plain tl.sum over the k axis (elementwise mul then
# reduction) rather than tl.dot, so the accumulation carries no extra scale
# factor.  Each (m, n) program loads its own x[m, :K] row once, broadcasts it
# to [BLOCK_M, K, BLOCK_N], multiplies by W^T[k, n], then reduces over k.
@triton.jit
def _sigmoid_linear_bias_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K)
    m_in = offs_m < M

    # sig[m, k] = sigmoid(x[m, k])
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    a = tl.load(a_ptrs, mask=m_in[:, None], other=0.0)
    sig = tl.sigmoid(a)                                  # [BLOCK_M, K]
    sig3 = sig[:, :, None]                               # [BLOCK_M, K, 1]

    # W^T[k, n] = W[n, k]  -> load W[n, k] block then permute to [K, BLOCK_N].
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptrs)                                  # [BLOCK_N, K]
    wt = tl.permute(w, (1, 0))                           # [K, BLOCK_N]
    wt3 = wt[None, :, :]                                 # [1, K, BLOCK_N]

    # out[m, n] = sum_k sig[m, k] * W^T[k, n]
    prod = sig3 * wt3                                    # [BLOCK_M, K, BLOCK_N]
    acc = tl.sum(prod, 1)                                # [BLOCK_M, BLOCK_N]

    b = tl.load(b_ptr + offs_n)
    bias = tl.load(bias_ptr + offs_n)
    acc = acc + b[None, :] + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_in[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.w = nn.Parameter(torch.randn(input_size, input_size))
        self.b = nn.Parameter(torch.randn(input_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.input_size
        K = self.input_size
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sigmoid_linear_bias_kernel[grid](
            x, self.w, self.b, self.bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
