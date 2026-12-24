import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_linear_kernel(
    X, Y, W, B, LIN,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # LIN[m, j] = (X @ Y)[m, n] @ W^T + B[j]
    #   = sum_n (sum_k X[m,k]*Y[k,n]) * W[j,n] + B[j]
    # All reductions in fp32 via tl.sum (no tl.dot) to match the fp32 reference.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    t = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        t += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        y_ptrs += BK * K

    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN): W[j, n]
    lin = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs)
        lin += tl.sum(t[:, None, :] * w[None, :, :], axis=2)
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    lin += bias[None, :]

    lin_ptrs = LIN + offs_m[:, None] * N + offs_n[None, :]
    tl.store(lin_ptrs, lin.to(LIN.dtype.element_ty))


@triton.jit
def _glu_dim0_kernel(
    LIN, OUT,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # out[m, j] = LIN[m, j] * sigmoid(LIN[m + M/2, j])   (m in [0, M/2))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    a = tl.load(LIN + offs_m[:, None] * N + offs_n[None, :])
    b = tl.load(LIN + (offs_m[:, None] + M // 2) * N + offs_n[None, :])
    res = a * tl.sigmoid(b)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], res.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # M=batch, K=input_size
        N = self.linear.weight.shape[0]   # linear out features = 2*hidden
        H = M // 2              # GLU output rows (dim=0 split)

        lin = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((H, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        _mm_linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, y, self.linear.weight, self.linear.bias, lin,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        _glu_dim0_kernel[(triton.cdiv(H, BM), triton.cdiv(N, BN))](
            lin, out, M, N,
            BM=BM, BN=BN,
        )
        return out
