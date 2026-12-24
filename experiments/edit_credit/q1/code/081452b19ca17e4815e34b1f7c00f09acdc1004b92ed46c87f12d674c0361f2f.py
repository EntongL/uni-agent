import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    OUT_N,  # output_features = N // 2
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Each program computes a BLOCK_M x BLOCK_N tile of the output (which is OUT_N wide)
    # We need to compute both halves: columns [pid_n*BLOCK_N : pid_n*BLOCK_N+BLOCK_N] and
    # columns [OUT_N + pid_n*BLOCK_N : OUT_N + pid_n*BLOCK_N+BLOCK_N]

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (N_full, K) where N_full = 2*OUT_N
    # We compute X @ W.t() so we need W rows: first half at offs_n, second half at OUT_N + offs_n

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is stored as (N_full, K), weight.t() is (K, N_full)
    # For first half: W[offs_n, :] -> (BLOCK_N, BLOCK_K), we need (BLOCK_K, BLOCK_N)
    w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) first half
    w2_ptrs = W_ptr + (OUT_N + offs_n[None, :]) * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) second half

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)  # (BLOCK_M, BLOCK_K)
        w1_tile = tl.load(w1_ptrs)  # (BLOCK_K, BLOCK_N)
        w2_tile = tl.load(w2_ptrs)  # (BLOCK_K, BLOCK_N)
        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)
        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    # Load bias
    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + OUT_N + offs_n
    b1 = tl.load(b1_ptrs)  # (BLOCK_N,)
    b2 = tl.load(b2_ptrs)  # (BLOCK_N,)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    sig = tl.sigmoid(acc2)
    result = acc1 * sig

    # Store output: (M, OUT_N)
    out_ptrs = Out_ptr + offs_m[:, None] * OUT_N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N_full = 2 * self.output_features
        OUT_N = self.output_features

        weight = self.linear.weight  # (N_full, K)
        bias = self.linear.bias  # (N_full,)

        out = torch.empty((M, OUT_N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(OUT_N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(OUT_N, BLOCK_N))
        _matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N_full, K,
            OUT_N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
