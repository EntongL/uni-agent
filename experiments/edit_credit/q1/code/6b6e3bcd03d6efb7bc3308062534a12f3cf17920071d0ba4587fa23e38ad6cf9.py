import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_store(X, W, B, OUT, offs_m, offs_n, K, N1, N2, m_mask,
                BM: tl.constexpr, BN: tl.constexpr):
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K):
        a = tl.load(X + offs_m * K + k, mask=m_mask, other=0.0)
        b = tl.load(W + offs_n * K + k)
        acc += a[:, None] * b[None, :]
    bias = tl.load(B + offs_n)
    acc += bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]
    tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None])


@triton.jit
def _gemm_store_masked(X, W, B, OUT, offs_m, offs_n, K, N1, N2, m_mask,
                       n_mask,
                       BM: tl.constexpr, BN: tl.constexpr):
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K):
        a = tl.load(X + offs_m * K + k, mask=m_mask, other=0.0)
        b = tl.load(W + offs_n * K + k, mask=n_mask, other=0.0)
        acc += a[:, None] * b[None, :]
    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]
    tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _fused_linear_cat_add_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < M

    n_start = pid_n * BN
    n_end = n_start + BN
    in_l1 = n_end <= N1
    in_l2 = n_start >= N1

    if in_l1:
        offs_n = n_start + tl.arange(0, BN)
        _gemm_store(X, W1, B1, OUT, offs_m, offs_n, K, N1, N2, m_mask,
                    BM, BN)
    elif in_l2:
        offs_n = n_start + tl.arange(0, BN)
        _gemm_store(X, W2, B2, OUT, offs_m, offs_n - N1, K, N1, N2, m_mask,
                    BM, BN)
    else:
        offs_n1 = n_start + tl.arange(0, BN)
        n1_mask = offs_n1 < N1
        _gemm_store_masked(X, W1, B1, OUT, offs_m, offs_n1, K, N1, N2,
                           m_mask, n1_mask, BM, BN)
        offs_n2 = n_start + tl.arange(0, BN)
        n2_mask = offs_n2 >= N1
        _gemm_store_masked(X, W2, B2, OUT, offs_m, offs_n2 - N1, K, N1, N2,
                           m_mask, n2_mask, BM, BN)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W1 = self.linear1.weight
        B1 = self.linear1.bias
        W2 = self.linear2.weight
        B2 = self.linear2.bias
        N1 = W1.shape[0]
        N2 = W2.shape[0]
        dev = x.device
        out = torch.empty((M, N1 + N2), device=dev, dtype=x.dtype)

        BM = 16
        BN = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N1 + N2, BN))
        _fused_linear_cat_add_kernel[grid](
            x, W1, B1, W2, B2, out,
            M, N1, N2, K,
            BM=BM, BN=BN,
        )
        return out
