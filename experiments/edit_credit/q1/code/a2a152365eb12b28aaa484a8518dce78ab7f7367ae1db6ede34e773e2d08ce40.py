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

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]
    w2_ptrs = W_ptr + (offs_n[:, None] + N) * K + offs_k[None, :]

    b1_ptrs = B_ptr + offs_n
    b2_ptrs = B_ptr + offs_n + N

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for _ in tl.range(0, K, BLOCK_K):
        x_tile = tl.load(x_ptrs)
        w1_tile = tl.load(w1_ptrs)
        w2_tile = tl.load(w2_ptrs)

        acc1 = tl.dot(x_tile, tl.trans(w1_tile), acc1)
        acc2 = tl.dot(x_tile, tl.trans(w2_tile), acc2)

        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    b1 = tl.load(b1_ptrs)
    b2 = tl.load(b2_ptrs)

    acc1 = acc1 + b1[None, :]
    acc2 = acc2 + b2[None, :]

    sigmoid_acc2 = tl.sigmoid(acc2)
    result = acc1 * sigmoid_acc2

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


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

        weight = self.linear.weight
        bias = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 64
        BK = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        _matmul_glu_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=BM,
            BLOCK_N=BN,
            BLOCK_K=BK,
        )

        return out
