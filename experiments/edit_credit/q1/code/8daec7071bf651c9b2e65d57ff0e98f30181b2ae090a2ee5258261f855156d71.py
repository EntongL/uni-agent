import torch
import torch.nn as nn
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
    # We need lin[:, i] and lin[:, i+N] for i in [0, N)
    # lin = X @ W.t() + B
    # W is stored as (2*N, K), so W.t()[k, j] = W[j, k]

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # For the first half: W indices are offs_n (0..N-1)
    # For the second half: W indices are offs_n + N (N..2N-1)
    w1_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) for first half
    w2_ptrs = W_ptr + (offs_n[None, :] + N) * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) for second half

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

    # Load biases
    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + offs_n + N
    b1 = tl.load(b1_ptrs)  # (BLOCK_N,)
    b2 = tl.load(b2_ptrs)  # (BLOCK_N,)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    sigmoid_acc2 = tl.sigmoid(acc2)
    result = acc1 * sigmoid_acc2

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        # Store weight and bias as buffers to mimic nn.Linear
        # We need to initialize them the same way nn.Linear does
        # But since the evaluator will call model.npu() and then model(*inputs),
        # we need to handle weight/bias initialization.
        # Actually, looking at the reference, the Model uses nn.Linear which has
        # learnable parameters. We need to replicate this.
        # Let me use nn.Linear but access its parameters in the kernel.
        self.linear = nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        M = x.shape[0]
        K = self.input_features
        N = self.output_features

        weight = self.linear.weight  # (2*N, K)
        bias = self.linear.bias      # (2*N,)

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
