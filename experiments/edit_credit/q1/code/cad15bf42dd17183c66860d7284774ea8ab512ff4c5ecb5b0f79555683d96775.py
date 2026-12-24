import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(
    X, Y, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # X: (M, K)  = x @ y  (M=batch, K=input_size)
    # W: (N, K)  = linear weight, N = 2*hidden
    # B: (N,)    = linear bias
    # OUT: (M, N//2)
    # OUT[m, n] = (X @ W[:, n]) * sigmoid(X @ W[:, n + N//2])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    N_half = N // 2

    # pointers for X (M, K)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # pointers for W (N, K): row n and row n + N_half
    w1_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    w2_ptrs = W + (offs_n[:, None] + N_half) * K + offs_k[None, :]

    acc1 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        w1 = tl.load(w1_ptrs)
        w2 = tl.load(w2_ptrs)
        acc1 += tl.dot(a, tl.trans(w1))
        acc2 += tl.dot(a, tl.trans(w2))
        x_ptrs += BK
        w1_ptrs += BK
        w2_ptrs += BK

    b1 = tl.load(B + offs_n)
    b2 = tl.load(B + offs_n + N_half)
    acc1 += b1[None, :]
    acc2 += b2[None, :]

    # GLU: a * sigmoid(b)
    out = acc1 * tl.sigmoid(acc2)

    out_ptrs = OUT + offs_m[:, None] * N_half + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape  # M=batch, K=input_size
        N = self.linear.weight.shape[0]  # 2*hidden
        N_half = N // 2

        # Step 1: x @ y  -> (M, K)
        xy = torch.mm(x, y)

        W = self.linear.weight  # (N, K)
        B = self.linear.bias    # (N,)

        out = torch.empty((M, N_half), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N_half, BN))
        _mm_glu_kernel[grid](
            xy, W, B, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
