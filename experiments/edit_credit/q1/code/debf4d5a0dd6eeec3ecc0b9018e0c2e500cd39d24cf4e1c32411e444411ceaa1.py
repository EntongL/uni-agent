import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_glu_fused_kernel(
    X, W, B, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # X is (M, K) row-major
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is (2*N, K) row-major; we need W[j, :] and W[j+N, :]
    w1_ptrs = W + offs_n[None, :] * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) first half
    w2_ptrs = W + (offs_n[None, :] + N) * K + offs_k[:, None]  # (BLOCK_K, BLOCK_N) second half

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for _ in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)  # (BLOCK_M, BLOCK_K)
        w1_tile = tl.load(w1_ptrs)  # (BLOCK_K, BLOCK_N)
        w2_tile = tl.load(w2_ptrs)  # (BLOCK_K, BLOCK_N)
        acc1 = tl.dot(x_tile, w1_tile, acc1)
        acc2 = tl.dot(x_tile, w2_tile, acc2)
        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    # Load biases: B is (2*N,)
    b1 = tl.load(B + offs_n)  # (BLOCK_N,)
    b2 = tl.load(B + offs_n + N)  # (BLOCK_N,)

    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: out = acc1 * sigmoid(acc2)
    out = acc1 * tl.sigmoid(acc2)

    # Store to Out (M, N)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.linear = torch.nn.Linear(input_features, 2 * output_features)

    def forward(self, x):
        M = x.shape[0]
        K = self.input_features
        N = self.output_features
        W = self.linear.weight  # (2*N, K)
        B = self.linear.bias    # (2*N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _matmul_glu_fused_kernel[grid](
            x, W, B, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
