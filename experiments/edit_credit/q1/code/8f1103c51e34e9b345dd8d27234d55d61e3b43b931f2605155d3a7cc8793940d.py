import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, OUT,
                  M, N1, N2, K,
                  BM: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr, BK: tl.constexpr):
    # Single fused program (no tl.dot; explicit elementwise matmul + reduction):
    #   x1[m, n1] = sum_k X[m, k] * W1[n1, k] + B1[n1]
    #   x2[m, n2] = sum_k X[m, k] * W2[n2, k] + B2[n2]
    #   OUT[m, n] = 2 * (n < N1 ? x1[m, n] : x2[m, n - N1])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    x = tl.load(X + offs_m[:, None] * K + offs_k[None, :])  # (BM, BK)

    # ---- GEMM 1: x1 (BM, BN1) ----
    offs_n1 = pid_n * BN1 + tl.arange(0, BN1)
    w1 = tl.load(W1 + offs_n1[:, None] * K + offs_k[None, :])  # (BN1, BK)
    acc1 = tl.sum(x[:, :, None] * w1[None, :, :], axis=1)      # (BM, BN1)
    b1 = tl.load(B1 + offs_n1)
    acc1 += b1[None, :]

    # ---- GEMM 2: x2 (BM, BN2) ----
    offs_n2 = pid_n * BN2 + tl.arange(0, BN2)
    w2 = tl.load(W2 + offs_n2[:, None] * K + offs_k[None, :])  # (BN2, BK)
    acc2 = tl.sum(x[:, :, None] * w2[None, :, :], axis=1)      # (BM, BN2)
    b2 = tl.load(B2 + offs_n2)
    acc2 += b2[None, :]

    # ---- cat + add (2x) ----
    out1_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n1[None, :]
    tl.store(out1_ptrs, (acc1 * 2.0).to(OUT.dtype.element_ty))

    out2_ptrs = OUT + offs_m[:, None] * (N1 + N2) + (N1 + offs_n2)[None, :]
    tl.store(out2_ptrs, (acc2 * 2.0).to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self.input_dim = input_dim
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2

    def forward(self, x):
        M = x.shape[0]
        K = self.input_dim
        N1 = self.output_dim1
        N2 = self.output_dim2

        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)

        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        BM = 16
        BN1 = 8
        BN2 = 16
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N1, BN1))
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N1, N2, K,
                            BM=BM, BN1=BN1, BN2=BN2, BK=BK)

        return out
