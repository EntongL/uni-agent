import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_store(X, W, B, OUT, offs_m, offs_n, K, N1, N2, m_mask,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n)
    acc += bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]
    tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None])


@triton.jit
def _gemm_store_masked(X, W, B, OUT, offs_m, offs_n, K, N1, N2, m_mask,
                       n_mask,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]
    tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _fused_linear_cat_add_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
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
                    BM, BN, BK)
    elif in_l2:
        offs_n = n_start + tl.arange(0, BN)
        _gemm_store(X, W2, B2, OUT, offs_m, offs_n - N1, K, N1, N2, m_mask,
                    BM, BN, BK)
    else:
        # straddles boundary N1.
        # linear1 valid out cols: [n_start, N1)
        offs_n1 = n_start + tl.arange(0, BN)
        n1_mask = offs_n1 < N1
        _gemm_store_masked(X, W1, B1, OUT, offs_m, offs_n1, K, N1, N2,
                           m_mask, n1_mask, BM, BN, BK)
        # linear2 valid out cols: [N1, n_end)
        offs_n2 = n_start + tl.arange(0, BN)
        n2_mask = offs_n2 >= N1
        _gemm_store_masked(X, W2, B2, OUT, offs_m, offs_n2 - N1, K, N1, N2,
                           m_mask, n2_mask, BM, BN, BK)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        W1 = self.linear1.weight  # (N1, K)
        B1 = self.linear1.bias    # (N1,)
        W2 = self.linear2.weight  # (N2, K)
        B2 = self.linear2.bias    # (N2,)
        N1 = W1.shape[0]
        N2 = W2.shape[0]
        dev = x.device
        out = torch.empty((M, N1 + N2), device=dev, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(max(N1, N2)), 64)
        BK = min(triton.next_power_of_2(K), 32)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N1 + N2, BN))
        _fused_linear_cat_add_kernel[grid](
            x, W1, B1, W2, B2, out,
            M, N1, N2, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
