import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(A, B, Bias, C,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: (M, K), B: (N, K), Bias: (N,), C: (M, N)
    # C = A @ B^T + Bias
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)

    for _ in range(0, K, BK):
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc = tl.dot(a, b, acc, input_precision="ieee")

        a_ptrs += BK
        b_ptrs += BK

    bias_mask = offs_n < N
    bias = tl.load(Bias + offs_n, mask=bias_mask, other=0.0)
    acc += bias[None, :]

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _log2_abs_kernel(X, Y, total_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = torch.nn.ModuleDict(
            {"linear1": torch.nn.Linear(in_features, out_features),
             "linear2": torch.nn.Linear(out_features, out_features)}
        )

    def forward(self, x):
        M, K = x.shape
        N1 = self.module_dict["linear1"].out_features
        K2 = self.module_dict["linear1"].out_features
        N2 = self.module_dict["linear2"].out_features

        W1 = self.module_dict["linear1"].weight.contiguous()
        b1 = self.module_dict["linear1"].bias.contiguous()
        W2 = self.module_dict["linear2"].weight.contiguous()
        b2 = self.module_dict["linear2"].bias.contiguous()
        x = x.contiguous()

        buf1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        buf2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _matmul_bias_kernel[grid1](x, W1, b1, buf1, M, N1, K, BM=BM, BN=BN, BK=BK)

        total_elements = M * N1
        BLOCK_SIZE = 256
        grid2 = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _log2_abs_kernel[grid2](buf1, buf2, total_elements, BLOCK_SIZE=BLOCK_SIZE)

        grid3 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _matmul_bias_kernel[grid3](buf2, W2, b2, out, M, N2, K2, BM=BM, BN=BN, BK=BK)

        return out
