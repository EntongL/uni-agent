import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes a BLOCK_M x BLOCK_N tile of the output
    # Output shape: (M, N) where N = output_features
    # Linear layer output shape: (M, 2*N)
    # GLU: out[:, i] = lin[:, i] * sigmoid(lin[:, i + N])

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K), W is (2*N, K) so W.t() is (K, 2*N)
    # We need lin[:, :N] and lin[:, N:2N]
    # lin = X @ W.t() + B
    # For column n in [0, N): lin_mn = sum_k X[m,k] * W[n,k] + B[n]
    # For column n+N in [0, N): lin_mnN = sum_k X[m,k] * W[n+N,k] + B[n+N]

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is stored as (2*N, K), we need W[n, :] and W[n+N, :]
    w_ptrs_gate = W_ptr + offs_n[:, None] * K + offs_k[None, :]  # (BLOCK_N, BLOCK_K) for gate part
    w_ptrs_val = W_ptr + (offs_n[:, None] + N) * K + offs_k[None, :]  # (BLOCK_N, BLOCK_K) for value part

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc_val = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)  # (BLOCK_M, BLOCK_K)
        w_gate_tile = tl.load(w_ptrs_gate)  # (BLOCK_N, BLOCK_K)
        w_val_tile = tl.load(w_ptrs_val)  # (BLOCK_N, BLOCK_K)

        # acc_gate += x_tile @ w_gate_tile^T
        acc_gate = tl.dot(x_tile, tl.trans(w_gate_tile), acc_gate)
        acc_val = tl.dot(x_tile, tl.trans(w_val_tile), acc_val)

        x_ptrs += BLOCK_K
        w_ptrs_gate += BLOCK_K
        w_ptrs_val += BLOCK_K

    # Load biases
    b_gate_ptrs = B_ptr + offs_n
    b_val_ptrs = B_ptr + offs_n + N
    b_gate = tl.load(b_gate_ptrs)  # (BLOCK_N,)
    b_val = tl.load(b_val_ptrs)  # (BLOCK_N,)

    acc_gate += b_gate[None, :]
    acc_val += b_val[None, :]

    # GLU: out = val * sigmoid(gate)
    gate_sigmoid = tl.sigmoid(acc_gate)
    result = acc_val * gate_sigmoid

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, 2 * output_features)
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, x):
        M, K = x.shape
        N = self.output_features
        weight = self.linear.weight  # (2*N, K)
        bias = self.linear.bias  # (2*N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 128)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
