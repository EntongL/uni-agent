import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N_out, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        # x_tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        # w1_tile: (BLOCK_K, BLOCK_N) - W is (2*N_out, K), so W[n, k] is at W_ptr + n*K + k
        # We need W[offs_n, offs_k] transposed -> (BLOCK_K, BLOCK_N)
        w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
        w2_ptrs = W_ptr + (offs_n[None, :] + N_out) * K + offs_k[:, None]
        w1_tile = tl.load(w1_ptrs)
        w2_tile = tl.load(w2_ptrs)
        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)

    # Load biases
    offs_n_final = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    bias1 = tl.load(B_ptr + offs_n_final)
    bias2 = tl.load(B_ptr + offs_n_final + N_out)

    acc1 = acc1 + bias1[None, :]
    acc2 = acc2 + bias2[None, :]

    # GLU: acc1 * sigmoid(acc2)
    result = acc1 * tl.sigmoid(acc2)

    out_ptrs = Out_ptr + offs_m[:, None] * N_out + offs_n_final[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self.output_features = output_features

    def forward(self, x):
        M, K = x.shape
        N_out = self.output_features
        weight = self.linear.weight  # (2*N_out, K)
        bias = self.linear.bias      # (2*N_out,)

        out = torch.empty((M, N_out), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 32
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_out, BLOCK_N))
        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N_out, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
