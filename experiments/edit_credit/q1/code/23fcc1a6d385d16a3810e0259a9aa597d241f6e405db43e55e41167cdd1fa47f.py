import torch
import torch.nn as nn
import triton
import triton.language as tl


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

    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # w stored as Linear weight [out=N, in=K]; element (n,k) at w[n*K+k].
    # We need A'[(m,k)*N+n] == W^T[k,n] = w[n,k], so load a W block and transpose.
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        sig = tl.sigmoid(a)
        w = tl.load(w_ptrs)  # shape [BLOCK_K, BLOCK_N] == W^T[k, n]
        acc = tl.dot(sig, w, acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # out[m, n] = acc[m, n] + b[n] + bias[n]
    b = tl.load(b_ptr + offs_n)
    bias = tl.load(bias_ptr + offs_n)
    acc = acc + b[None, :] + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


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
