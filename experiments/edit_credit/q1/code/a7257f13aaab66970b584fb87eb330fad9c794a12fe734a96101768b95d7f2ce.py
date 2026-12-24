import torch
import triton
import triton.language as tl


@triton.jit
def _fused_two_linear_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                             M, N1, N2, K,
                             BM: tl.constexpr, BN2: tl.constexpr,
                             BN1: tl.constexpr, BK: tl.constexpr):
    # out (h2) = Linear2(Linear1(eq(x,x)))
    # h1[m, n1] = sum_k eq(x)[m,k] * w1[n1, k] + b1[n1]
    # h2[m, n2] = sum_n1 h1[m, n1] * w2[n2, n1] + b2[n2]
    pid_n2 = tl.program_id(0)

    offs_m = tl.arange(0, BM)
    offs_n2 = pid_n2 * BN2 + tl.arange(0, BN2)
    mask_m = offs_m < M
    mask_n2 = offs_n2 < N2

    acc = tl.zeros((BM, BN2), dtype=tl.float32)
    for n1_start in range(0, N1, BN1):
        offs_n1 = n1_start + tl.arange(0, BN1)
        mask_n1 = offs_n1 < N1
        # compute h1 tile (BM, BN1)
        h1 = tl.zeros((BM, BN1), dtype=tl.float32)
        for k in range(0, K, BK):
            offs_k = k + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            a = tl.where(x == x, 1.0, 0.0)
            w1t = tl.load(w1_ptr + offs_n1[None, :] * K + offs_k[:, None],
                          mask=mask_n1[None, :] & mask_k[:, None], other=0.0)
            h1 += tl.dot(a, w1t)
        b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
        h1 += b1[None, :]
        # w2 tile (BN1, BN2): w2[n1, n2] = w2_ptr[n2 * N1 + n1]
        w2t = tl.load(w2_ptr + offs_n1[:, None] + offs_n2[None, :] * N1,
                      mask=mask_n1[:, None] & mask_n2[None, :], other=0.0)
        acc += tl.dot(h1, w2t)

    b2 = tl.load(b2_ptr + offs_n2, mask=mask_n2, other=0.0)
    acc += b2[None, :]
    tl.store(out_ptr + offs_m[:, None] * N2 + offs_n2[None, :], acc,
             mask=mask_m[:, None] & mask_n2[None, :])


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
        w2 = self.dim2.weight
        b2 = self.dim2.bias
        N2 = w2.shape[0]

        h2 = torch.empty((M, N2), dtype=torch.float32, device=x.device)
        BM = 64
        BN2 = 64
        BN1 = 32
        BK = 32
        grid = (triton.cdiv(N2, BN2),)
        _fused_two_linear_kernel[grid](x, w1, b1, w2, b2, h2,
                                       M, N1, N2, K,
                                       BM=BM, BN2=BN2, BN1=BN1, BK=BK)

        out = torch.empty((M, M), dtype=torch.float32, device=x.device)
        BM3, BN3, BK3 = 32, 32, 32
        grid3 = (triton.cdiv(M, BM3), triton.cdiv(M, BN3))
        _mm_kernel[grid3](h2, out, M, N2,
                          BM=BM3, BN=BN3, BK=BK3)
        return out
