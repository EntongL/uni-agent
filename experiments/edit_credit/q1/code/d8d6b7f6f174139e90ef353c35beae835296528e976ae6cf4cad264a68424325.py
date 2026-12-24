import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_linear_kernel(
    X, Y, W, B, OUT,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # OUT[m, j] = (X @ Y)[m, n] @ W^T + B[j]
    #   = sum_n (sum_k X[m,k]*Y[k,n]) * W[j,n] + B[j]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * K

    # acc = (X @ Y)[m, n]
    # OUT[m, j] = sum_n acc[m, n] * W[j, n] + B[j]
    # W is (N, K) row-major: W[j, n] at W + j*K + n
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN): W[j, n]
    out_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs)
        out_acc = tl.dot(acc, w, out_acc)
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    out_acc += bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out_acc.to(OUT.dtype.element_ty))


@triton.jit
def _glu_kernel(
    A, OUT,
    H,
    BLOCK: tl.constexpr,
):
    # A is (M, 2H) row-major. OUT[m, j] = A[m, j] * sigmoid(A[m, j + H])
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + offs)
    b = tl.load(A + offs + H)
    res = a * tl.sigmoid(b)
    tl.store(OUT + offs, res.to(OUT.dtype.element_ty))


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

        lin = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_linear_kernel[grid](
            x, y, self.linear.weight, self.linear.bias, lin,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        total = M * H
        BLOCK = 128
        _glu_kernel[(triton.cdiv(total, BLOCK),)](
            lin, out, H, BLOCK=BLOCK,
        )
        return out
