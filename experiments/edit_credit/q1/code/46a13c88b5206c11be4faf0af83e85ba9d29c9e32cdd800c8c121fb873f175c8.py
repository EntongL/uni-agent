import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _gemm_relu_kernel(
    A, B, C, bias,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    bn = tl.load(bias + rn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        b_ptrs = B + rn[None, :] * K + rk[:, None]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)

    acc += bn[None, :]
    acc = tl.maximum(acc, 0)

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _gemm_tril_kernel(
    A, B, C, bias,
    M, N, K,
    diagonal,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    bn = tl.load(bias + rn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        b_ptrs = B + rn[None, :] * K + rk[:, None]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)

    acc += bn[None, :]

    # tril mask: keep (i,j) if j <= i + diagonal
    mask = rn[None, :] <= (rm[:, None] + diagonal)
    acc = tl.where(mask, acc, 0.0)

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.nf1 = num_features1
        self.nf2 = num_features2
        self.nf3 = num_features3

    def forward(self, x):
        w1 = self.sequential[0].weight  # (nf2, nf1)
        b1 = self.sequential[0].bias    # (nf2,)
        w2 = self.sequential[2].weight  # (nf3, nf2)
        b2 = self.sequential[2].bias    # (nf3,)

        M = x.shape[0]
        K1 = self.nf1
        N1 = self.nf2
        K2 = self.nf2
        N2 = self.nf3

        x_contig = x.contiguous()
        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_relu_kernel[grid1](
            x_contig, w1, h, b1,
            M, N1, K1,
            BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
        )

        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_tril_kernel[grid2](
            h, w2, out, b2,
            M, N2, K2,
            self.diagonal,
            BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2,
        )

        return out
