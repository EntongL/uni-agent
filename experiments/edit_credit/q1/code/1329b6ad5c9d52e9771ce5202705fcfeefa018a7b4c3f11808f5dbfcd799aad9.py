import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_linear_glu_kernel(
    X, Y, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Fused:  t = X @ Y ;  lin = t @ W^T + B ;  out = lin[:, :N/2] * sigmoid(lin[:, N/2:])
    # All reductions done in fp32 via tl.sum (no tl.dot) to match the fp32 reference.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    # t[m, n] = sum_k X[m, k] * Y[k, n]
    t = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        t += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        y_ptrs += BK * K

    # lin[m, j] = sum_n t[m, n] * W[j, n] + B[j]
    # W is (N, K) row-major: W[j, n] at W + j*K + n
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN): W[j, n]
    lin = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs)
        lin += tl.sum(t[:, None, :] * w[None, :, :], axis=2)
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    lin += bias[None, :]

    # GLU: out[m, j] = lin[m, j] * sigmoid(lin[m, j + N/2])
    # lin[:, j] is at lin + m*N + j ; lin[:, j + N/2] at lin + m*N + j + N/2
    a_ptrs = lin + offs_m[:, None] * N + offs_n[None, :]
    b_ptrs = lin + offs_m[:, None] * N + (offs_n[None, :] + N // 2)
    a = tl.load(a_ptrs)
    b = tl.load(b_ptrs)
    res = a * tl.sigmoid(b)

    out_ptrs = OUT + offs_m[:, None] * (N // 2) + offs_n[None, :]
    tl.store(out_ptrs, res.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # M=batch, K=input_size
        N = self.linear.weight.shape[0]   # linear out features = 2*hidden
        H = N // 2              # GLU output width

        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(H, BN))
        _mm_linear_glu_kernel[grid](
            x, y, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
