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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # ---- GEMM1: acc = mm(x, y)  -> (M, N) ----
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * K

    # ---- GEMM2: out = mm(acc, W) + B ; W is (N, 2N) row-major ----
    # out[m, j] = sum_k acc[m, k] * W[k, j]   (a = acc, b = W[:, j])
    # GLU: a = out[:, j], b = out[:, j + N]; result = a * sigmoid(b)
    w_ptrs_a = W + offs_k[:, None] * (2 * N) + offs_n[None, :]          # (BK, BN) W[k, j]
    w_ptrs_b = W + offs_k[:, None] * (2 * N) + (offs_n[None, :] + N)    # (BK, BN) W[k, j+N]

    a = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    b = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, N, BK):
        wa = tl.load(w_ptrs_a)
        wb = tl.load(w_ptrs_b)
        a = tl.dot(acc, wa, a)
        b = tl.dot(acc, wb, b)
        w_ptrs_a += BK * (2 * N)
        w_ptrs_b += BK * (2 * N)

    ba = tl.load(B + offs_n)
    bb = tl.load(B + offs_n + N)
    a = a + ba[None, :]
    b = b + bb[None, :]

    out = a * tl.sigmoid(b)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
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

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_glu_kernel[grid](
            x, y, W, B, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
