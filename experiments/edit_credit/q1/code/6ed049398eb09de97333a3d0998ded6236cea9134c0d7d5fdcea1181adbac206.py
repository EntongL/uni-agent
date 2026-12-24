import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # C[m, n] = sum_k A[m, k] * B[k, n]
    #   A: (M, K) row-major, B: (K, N) row-major, C: (M, N) row-major
    # fp32 accumulate to match the fp32 reference.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs).to(tl.float32)
        b = tl.load(b_ptrs).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        a_ptrs += BK
        b_ptrs += BK * N

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _glu_kernel(
    LIN, OUT,
    H,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # out[m, j] = lin[m, j] * sigmoid(lin[m, j + H])
    #   LIN: (M, 2H) row-major, OUT: (M, H) row-major
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = pid_n * BN + tl.arange(0, BN)

    a = tl.load(LIN + offs_m[:, None] * (2 * H) + offs_j[None, :]).to(tl.float32)
    b = tl.load(LIN + offs_m[:, None] * (2 * H) + (offs_j[None, :] + H)).to(tl.float32)

    res = a * tl.sigmoid(b)

    out_ptrs = OUT + offs_m[:, None] * H + offs_j[None, :]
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

        dev = x.device
        dt = x.dtype

        # Stage 1: t = x @ y   (M, K) @ (K, K) -> (M, K)
        t = torch.empty((M, K), device=dev, dtype=dt)
        BM1, BN1, BK1 = 16, 16, 16
        _gemm_kernel[(triton.cdiv(M, BM1), triton.cdiv(K, BN1))](
            x, y, t, M, K, K, BM=BM1, BN=BN1, BK=BK1,
        )

        # Stage 2: lin = t @ W^T + B   (M, K) @ (K, N) -> (M, N)
        W = self.linear.weight          # (N, K) row-major
        B = self.linear.bias            # (N,)
        lin = torch.empty((M, N), device=dev, dtype=dt)
        BM2, BN2, BK2 = 16, 16, 16
        _gemm_kernel[(triton.cdiv(M, BM2), triton.cdiv(N, BN2))](
            t, W.t(), lin, M, N, K, BM=BM2, BN=BN2, BK=BK2,
        )
        lin += B[None, :]

        # Stage 3: out = GLU(lin)   (M, N) -> (M, H)
        out = torch.empty((M, H), device=dev, dtype=dt)
        BM3, BN3 = 16, 16
        _glu_kernel[(triton.cdiv(M, BM3), triton.cdiv(H, BN3))](
            lin, out, H, BM=BM3, BN=BN3,
        )
        return out
