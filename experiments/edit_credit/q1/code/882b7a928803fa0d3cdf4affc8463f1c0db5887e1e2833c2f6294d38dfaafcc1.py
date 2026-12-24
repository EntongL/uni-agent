import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Sigmoid -> Linear -> +bias for this episode's reference:
#   y   = sigmoid(x)                       (M x K)
#   out = Linear(y) + self.bias
#     = y @ W^T + b + bias
#   out[m, n] = sum_k sigmoid(x[m, k]) * W[n, k] + b[n] + bias[n]
#
# One Triton GEMM: A[m, k] = sigmoid(x[m, k]);  B[k, n] = W^T[k, n] = W[n, k].
# tl.dot(A, B) accumulates sum_k over the full K (no manual scale).
@triton.jit
def _sigmoid_linear_bias_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W[n, k] block loaded as [BLOCK_K, BLOCK_N] == W^T[k, n].
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, K, BLOCK_K):
        xk = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)   # [BLOCK_M, BLOCK_K]
        sig = tl.sigmoid(xk)                                    # A[m, k]
        wk = tl.load(w_ptrs)                                    # [BLOCK_K, BLOCK_N] == B[k, n]
        acc = tl.dot(sig, wk, acc)                              # C[m, n] = sum_k A[m,k]*B[k,n]
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(b_ptr + offs_n)
    bias = tl.load(bias_ptr + offs_n)
    acc = acc + b[None, :] + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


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
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sigmoid_linear_bias_kernel[grid](
            x, self.w, self.b, self.bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
