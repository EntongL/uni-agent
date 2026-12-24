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
    #   X: (M, K)   Y: (K, K)   W: (N, K) row-major   B: (N,)   OUT: (M, N/2)
    #   t[m, n]   = sum_k X[m, k] * Y[k, n]          (n in [0, K))
    #   lin[m, j] = sum_n t[m, n] * W[j, n] + B[j]   (j in [0, N))
    #   out[m, j] = lin[m, j] * sigmoid(lin[m, j + N/2])   (j in [0, N/2))
    # GEMMs accumulated in fp32 to match the fp32 reference (fp16 accum overflows here).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)   # output (GLU) columns, width N/2
    offs_k = tl.arange(0, BK)

    # ---- GEMM 1: t[m, n] = sum_k X[m, k] * Y[k, n]  (n in [0, K)) ----
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]
    t = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs).to(tl.float32)
        b = tl.load(y_ptrs).to(tl.float32)
        t += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BK
        y_ptrs += BK * K

    # ---- GEMM 2: reduce over the full N (=2H) columns of t ----
    # a_acc[m, j] = sum_n t[m, n] * W[j, n] + B[j]          (first GLU half)
    # b_acc[m, j] = sum_n t[m, n] * W[j + N/2, n] + B[j+N/2] (second GLU half)
    # W is (N, K) row-major: W[j, n] at W + j*K + n
    w_a_ptrs = W + offs_n[None, :] * K + offs_k[:, None]                 # (BK, BN): W[j, n]
    w_b_ptrs = W + (offs_n[None, :] + N // 2) * K + offs_k[:, None]      # (BK, BN): W[j+N/2, n]
    a_acc = tl.zeros((BM, BN), dtype=tl.float32)
    b_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, N, BK):
        wa = tl.load(w_a_ptrs).to(tl.float32)
        wb = tl.load(w_b_ptrs).to(tl.float32)
        a_acc += tl.sum(t[:, None, :] * wa[None, :, :], axis=2)
        b_acc += tl.sum(t[:, None, :] * wb[None, :, :], axis=2)
        w_a_ptrs += BK
        w_b_ptrs += BK

    bias_a = tl.load(B + offs_n).to(tl.float32)
    bias_b = tl.load(B + offs_n + N // 2).to(tl.float32)
    a_acc += bias_a[None, :]
    b_acc += bias_b[None, :]

    # GLU
    res = a_acc * tl.sigmoid(b_acc)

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
