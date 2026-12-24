import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_glu_kernel(
    X, Y, W, B, OUT,
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Reference operator:
    #   z    = mm(x, y)            (M, K)   [x:(M,K), y:(K,K)]
    #   lin  = Linear(K, 2H)(z)    (M, 2H)  [W:(2H,K), B:(2H,)]
    #   out  = GLU(lin)            (M, H)   split 2H -> a,b (each H); a*sigmoid(b)
    #
    # Each program handles a (BM, H) row-block of the final GLU output.
    # We keep the full (BM, K) intermediate z in registers, then loop over
    # the H output columns in BN chunks.
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, K)
    offs_kk = tl.arange(0, BK)

    # ---- GEMM1: z = mm(x, y)  -> (BM, K) ----
    x_ptrs = X + offs_m[:, None] * K + offs_kk[None, :]
    y_ptrs = Y + offs_kk[:, None] * K + offs_k[None, :]

    z = tl.zeros((BM, K), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(y_ptrs)
        z = tl.dot(a, b, z)
        x_ptrs += BK
        y_ptrs += BK * K

    # ---- GEMM2 + GLU over H output columns in BN chunks ----
    # lin[m, r] = sum_k z[m, k] * W[r, k]
    # wt[k, j] = W[j, k] = W + j*K + k   (K, BN) tile
    # GLU: a = lin[:, j], b = lin[:, j + H]; result = a * sigmoid(b)
    offs_j = tl.arange(0, BN)
    for j0 in range(0, H, BN):
        wta = tl.load(W + offs_k[:, None] + (offs_j[None, :] + j0) * K)          # (K, BN) W[j0+j, k]
        wtb = tl.load(W + offs_k[:, None] + (offs_j[None, :] + j0 + H) * K)      # (K, BN) W[j0+j+H, k]

        a = tl.dot(z, wta)   # (BM, BN)
        b = tl.dot(z, wtb)   # (BM, BN)

        ba = tl.load(B + offs_j + j0)
        bb = tl.load(B + offs_j + j0 + H)
        a = a + ba[None, :]
        b = b + bb[None, :]

        out = a * tl.sigmoid(b)

        out_ptrs = OUT + offs_m[:, None] * H + (offs_j[None, :] + j0)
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

        out = torch.empty((M, H), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(H), 64)
        BK = 16

        grid = (triton.cdiv(M, BM),)
        _mm_glu_kernel[grid](
            x, y, W, B, out,
            M,
            K=K,
            H=H,
            BM=BM, BN=BN, BK=BK,
        )
        return out
