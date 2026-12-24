import torch
import triton
import triton.language as tl


@triton.jit
def _linear_eq_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # first linear: input is eq(x, x).to(float) == (x == x) ? 1.0 : 0.0
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        a = tl.where(x == x, 1.0, 0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mm_kernel(a_ptr, out_ptr,
               M, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # computes out = a @ a.t()  where a is (M, K)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(a_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)

    tl.store(out_ptr + offs_m[:, None] * M + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = torch.nn.Linear(input_dim, dim1)
        self.dim2 = torch.nn.Linear(dim1, dim2)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape

        w1 = self.dim1.weight
        b1 = self.dim1.bias
        N1 = w1.shape[0]
        h1 = torch.empty((M, N1), dtype=torch.float32, device=x.device)
        BM1, BN1, BK1 = 32, 32, 32
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _linear_eq_kernel[grid1](x, w1, b1, h1, M, N1, K,
                                 BM=BM1, BN=BN1, BK=BK1)

        w2 = self.dim2.weight
        b2 = self.dim2.bias
        N2 = w2.shape[0]
        h2 = torch.empty((M, N2), dtype=torch.float32, device=x.device)
        BM2, BN2, BK2 = 32, 32, 32
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_kernel[grid2](h1, w2, b2, h2, M, N2, N1,
                              BM=BM2, BN=BN2, BK=BK2)

        out = torch.empty((M, M), dtype=torch.float32, device=x.device)
        BM3, BN3, BK3 = 32, 32, 32
        grid3 = (triton.cdiv(M, BM3), triton.cdiv(M, BN3))
        _mm_kernel[grid3](h2, out, M, N2,
                          BM=BM3, BN=BN3, BK=BK3)
        return out
