import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_glu_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # X: (M, K), W: (2*N, K), B: (2*N,), Out: (M, N)
    # GLU: out[i,j] = (X@W.t())[i,j] * sigmoid((X@W.t())[i,j+N])

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X pointer: (M, K)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (2*N, K), we need W[j, :] for j in [0, 2*N)
    # For GLU: first half is W[0:N, :], second half is W[N:2*N, :]
    # W[j, k] is at W_ptr + j * K + k

    w1_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]  # (BLOCK_N, BLOCK_K) for first half
    w2_ptrs = W_ptr + (offs_n[:, None] + N) * K + offs_k[None, :]  # (BLOCK_N, BLOCK_K) for second half

    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + offs_n + N

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)  # (BLOCK_M, BLOCK_K)
        w1_tile = tl.load(w1_ptrs)  # (BLOCK_N, BLOCK_K)
        w2_tile = tl.load(w2_ptrs)  # (BLOCK_N, BLOCK_K)

        # acc1 += x @ w1^T => (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc1 = tl.dot(x_tile, tl.trans(w1_tile), acc1)
        acc2 = tl.dot(x_tile, tl.trans(w2_tile), acc2)

        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    b1 = tl.load(b1_ptrs)  # (BLOCK_N,)
    b2 = tl.load(b2_ptrs)  # (BLOCK_N,)

    acc1 = acc1 + b1[None, :]
    acc2 = acc2 + b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    sigmoid_acc2 = tl.sigmoid(acc2)
    result = acc1 * sigmoid_acc2

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        # We need to store weight and bias as buffers/parameters
        # The evaluator will set these from the reference model
        # We need to match the reference Model's parameters
        # Reference: self.linear = nn.Linear(input_features, 2 * output_features)
        # So weight shape: (2*output_features, input_features), bias shape: (2*output_features,)
        # We'll create our own linear layer to match
        import torch.nn as nn
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        M = x.shape[0]
        K = self.input_features
        N = self.output_features

        weight = self.linear.weight  # (2*N, K)
        bias = self.linear.bias  # (2*N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return out
