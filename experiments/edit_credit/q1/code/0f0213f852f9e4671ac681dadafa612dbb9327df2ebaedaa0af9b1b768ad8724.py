import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_K_STEPS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # X: (M, K) row-major, X[m, k] at X_ptr + m*K + k
    # W: (2N, K) row-major, W[n, k] at W_ptr + n*K + k
    # We compute dot(X_tile (BM,BK), Wt_tile (BK,BN)) where Wt_tile[i,j] = W[offs_n[j], k_start+offs_k[i]]

    a_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # b1: first half of W (rows 0..N-1), accessed as (BK, BN) tile
    b1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]
    # b2: second half of W (rows N..2N-1), accessed as (BK, BN) tile
    b2_ptrs = W_ptr + (N + offs_n)[None, :] * K + offs_k[:, None]

    acc_g = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X_ptr.dtype.element_ty)
    acc_e = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X_ptr.dtype.element_ty)

    for ks in tl.range(0, NUM_K_STEPS):
        k_base = ks * BLOCK_SIZE_K
        a_mask = (offs_m[:, None] < M) & ((k_base + offs_k[None, :]) < K)
        b_mask = ((k_base + offs_k[:, None]) < K) & (offs_n[None, :] < N)

        a_tile = tl.load(a_ptrs + k_base, mask=a_mask, other=0.0)
        b1_tile = tl.load(b1_ptrs + k_base, mask=b_mask, other=0.0)
        b2_tile = tl.load(b2_ptrs + k_base, mask=b_mask, other=0.0)

        acc_g = tl.dot(a_tile, b1_tile, acc_g)
        acc_e = tl.dot(a_tile, b2_tile, acc_e)

    # Load and add biases
    bn_mask = offs_n < N
    bias_g = tl.load(B_ptr + offs_n, mask=bn_mask, other=0.0)
    bias_e = tl.load(B_ptr + N + offs_n, mask=bn_mask, other=0.0)

    acc_g += bias_g[None, :]
    acc_e += bias_e[None, :]

    # GLU: g * sigmoid(e)
    result = acc_g * tl.sigmoid(acc_e)

    # Store: Out (M, N)
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self._in_f = input_features
        self._out_f = output_features

    def forward(self, x):
        M, K = x.shape
        N = self._out_f
        W = self.linear.weight   # (2N, K)
        bias = self.linear.bias  # (2N,)

        output = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 32)
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if BK < 16:
            BK = 16

        num_k_steps = triton.cdiv(K, BK)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_glu_kernel[grid](
            x, W, bias, output,
            M, N, K,
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=BK,
            NUM_K_STEPS=num_k_steps,
        )
        return output
