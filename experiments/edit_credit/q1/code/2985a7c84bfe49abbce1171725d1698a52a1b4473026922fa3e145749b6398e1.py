import torch
import triton
import triton.language as tl


@triton.jit
def _mm_kernel(X, W, B, OUT,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # OUT[m, n] = sum_k X[m, k] * W[n, k] + B[n]
    # X: (M, K) row-major, W: (N, K) row-major (nn.Linear weight), B: (N,)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.static_range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


@triton.jit
def _catadd_kernel(X1, X2, OUT,
                   M, N1, N2,
                   BM: tl.constexpr, BN: tl.constexpr):
    # OUT[m, n] = 2 * (n < N1 ? X1[m, n] : X2[m, n - N1])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < (N1 + N2)
    mask = mask_m[:, None] & mask_n[None, :]

    is1 = offs_n < N1
    col1 = offs_n
    col2 = offs_n - N1

    p1 = X1 + offs_m[:, None] * N1 + col1[None, :]
    p2 = X2 + offs_m[:, None] * N2 + col2[None, :]

    m1 = mask & is1[None, :]
    m2 = mask & (~is1)[None, :]

    v1 = tl.load(p1, mask=m1, other=0.0)
    v2 = tl.load(p2, mask=m2, other=0.0)

    val = v1 + v2
    val = val * 2.0

    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]
    tl.store(out_ptrs, val.to(OUT.dtype.element_ty), mask=mask)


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

        x1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        x2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        BM = 16
        BN1 = 8
        BN2 = 16
        BK = 32

        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN1))
        _mm_kernel[grid1](x, w1, b1, x1, M, N1, K, BM=BM, BN=BN1, BK=BK)

        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _mm_kernel[grid2](x, w2, b2, x2, M, N2, K, BM=BM, BN=BN2, BK=BK)

        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)
        CBN = 8
        grid3 = (triton.cdiv(M, BM), triton.cdiv(N1 + N2, CBN))
        _catadd_kernel[grid3](x1, x2, out, M, N1, N2, BM=BM, BN=CBN)

        return out
