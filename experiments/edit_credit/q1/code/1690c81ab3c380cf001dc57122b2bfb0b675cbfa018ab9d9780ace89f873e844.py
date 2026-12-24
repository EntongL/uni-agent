import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(
    X, Y, W, B, OUT,
    M, K,
    N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Each program handles a (BM, N) row-block of the final GLU output.
    # N == K == input_size (mm(x,y) is square). We keep the full (BM, N)
    # intermediate in registers so GEMM2 can use it as its A-matrix.
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)

    # ---- GEMM1: acc = mm(x, y)  -> (BM, N) ----
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    # ---- GEMM2: out = mm(acc, W) + B ; W is (N, 2N) row-major ----
    # out[m, j] = sum_k acc[m, k] * W[k, j]   (a = acc (BM,N), b = W[:, j] (N,BN))
    # GLU: a = out[:, j], b = out[:, j + N]; result = a * sigmoid(b)
    offs_j = tl.arange(0, BN)
    w_a = tl.load(W + offs_n[:, None] * (2 * N) + offs_j[None, :])          # (N, BN) W[k, j]
    w_b = tl.load(W + offs_n[:, None] * (2 * N) + (offs_j[None, :] + N))    # (N, BN) W[k, j+N]

    a = tl.dot(acc, w_a)
    b = tl.dot(acc, w_b)

    ba = tl.load(B + offs_j)
    bb = tl.load(B + offs_j + N)
    a = a + ba[None, :]
    b = b + bb[None, :]

    out = a * tl.sigmoid(b)

    out_ptrs = OUT + offs_m[:, None] * N + offs_j[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # K == input_size
        N = K                    # mm(x, y) -> (M, N)

        W = self.linear.weight   # (2N, N)
        B = self.linear.bias     # (2N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = 16

        grid = (triton.cdiv(M, BM),)
        _mm_glu_kernel[grid](
            x, y, W, B, out,
            M, K,
            N=N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
