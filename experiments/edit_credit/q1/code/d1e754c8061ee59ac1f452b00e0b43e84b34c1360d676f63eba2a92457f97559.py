import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_tanh_pow_kernel(
    A_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    exponent,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W[n, k] -> transposed access
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BLOCK_SIZE_K
        w_ptrs += BLOCK_SIZE_K

    # bias: shape (N,)
    b_ptrs = B_ptr + offs_n
    b = tl.load(b_ptrs)
    acc += b[None, :]

    # tanh then power
    y = tl.tanh(acc)
    y = y ** exponent

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_m = (offs_m < M)[:, None]
    mask_n = (offs_n < N)[None, :]
    tl.store(c_ptrs, y.to(C_ptr.dtype.element_ty), mask=mask_m & mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent

    def forward(self, x):
        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias      # (N,)
        K = in_features_local = weight.shape[1]
        N = weight.shape[0]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BLOCK_SIZE_M = min(64, triton.next_power_of_2(M))
        BLOCK_SIZE_N = 64
        BLOCK_SIZE_K = 32

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _fused_linear_tanh_pow_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            float(self.exponent),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )
        return out.reshape(x.shape)
