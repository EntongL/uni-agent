import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm1_kernel(
    X, Y, Z,
    M,
    K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # z = mm(x, y)   x:(M,K)  y:(K,K)  z:(M,K)
    # z[m, n] = sum_k x[m, k] * y[k, n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * K + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        y_ptrs += BK * K

    z_ptrs = Z + offs_m[:, None] * K + offs_n[None, :]
    tl.store(z_ptrs, acc)


@triton.jit
def _gemm2_glu_kernel(
    Z, W, B, OUT,
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # lin[m, r] = sum_k z[m, k] * W[r, k] + B[r]   r in [0, 2H)
    # GLU: a = lin[:, j], b = lin[:, j + H]; out = a * sigmoid(b)
    # Each program: (BM, BN) tile of the H output columns.
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # z tile (BM, BK)
    z_ptrs = Z + offs_m[:, None] * K + offs_k[None, :]
    # W^T tiles: wt[k, j] = W[j, k] = W + j*K + k
    wta_ptrs = W + offs_k[:, None] + offs_j[None, :] * K          # (BK, BN) W[j, k]
    wtb_ptrs = W + offs_k[:, None] + (offs_j[None, :] + H) * K    # (BK, BN) W[j+H, k]

    acc_a = tl.zeros((BM, BN), dtype=Z.dtype.element_ty)
    acc_b = tl.zeros((BM, BN), dtype=Z.dtype.element_ty)
    for _ in range(0, K, BK):
        zt = tl.load(z_ptrs)
        wta = tl.load(wta_ptrs)
        wtb = tl.load(wtb_ptrs)
        acc_a = tl.dot(zt, wta, acc_a)
        acc_b = tl.dot(zt, wtb, acc_b)
        z_ptrs += BK
        wta_ptrs += BK
        wtb_ptrs += BK

    ba = tl.load(B + offs_j)
    bb = tl.load(B + offs_j + H)
    acc_a = acc_a + ba[None, :]
    acc_b = acc_b + bb[None, :]

    out = acc_a * tl.sigmoid(acc_b)

    out_ptrs = OUT + offs_m[:, None] * H + offs_j[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size, hidden_size * 2)  # For GLU

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape          # K == input_size
        H = self.hidden_size     # GLU output width

        W = self.linear.weight   # (2H, K)
        B = self.linear.bias     # (2H,)

        z = torch.empty((M, K), device=x.device, dtype=x.dtype)
        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16

        _gemm1_kernel[(triton.cdiv(M, BM), triton.cdiv(K, BN))](
            x, y, z, M,
            K=K, BM=BM, BN=BN, BK=BK,
        )
        _gemm2_glu_kernel[(triton.cdiv(M, BM), triton.cdiv(H, BN))](
            z, W, B, out, M,
            K=K, H=H, BM=BM, BN=BN, BK=BK,
        )
        return out
