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
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (2*N_out, K) so W.t() is (K, 2*N_out)
    # We need X @ W.t() for columns [pid_n*BN : (pid_n+1)*BN] and [pid_n*BN + N_out : (pid_n+1)*BN + N_out]
    # W row index for first half: offs_n (0..N_out-1)
    # W row index for second half: offs_n + N_out

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # First half of weight: rows offs_n
    w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
    # Second half of weight: rows offs_n + N_out
    w2_ptrs = W_ptr + (offs_n[None, :] + N_out) * K + offs_k[:, None]

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        w1_tile = tl.load(w1_ptrs)
        w2_tile = tl.load(w2_ptrs)
        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)
        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    # Load biases
    bias1 = tl.load(B_ptr + offs_n)
    bias2 = tl.load(B_ptr + offs_n + N_out)

    acc1 += bias1[None, :]
    acc2 += bias2[None, :]

    # GLU: acc1 * sigmoid(acc2)
    sig = tl.sigmoid(acc2)
    result = acc1 * sig

    out_ptrs = Out_ptr + offs_m[:, None] * N_out + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, x):
        M, K = x.shape
        N_out = self.output_features
        weight = self.linear.weight  # (2*N_out, K)
        bias = self.linear.bias      # (2*N_out,)

        out = torch.empty((M, N_out), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N_out), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N_out, BLOCK_N))
        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N_out, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
