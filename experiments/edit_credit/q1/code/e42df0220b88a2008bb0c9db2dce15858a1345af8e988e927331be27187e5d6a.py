import torch
import triton
import triton.language as tl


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

    offs_n = n_start + tl.arange(0, BN)
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + offs_n[None, :]

    if in_l1:
        w_idx = offs_n
        acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for k in range(0, K):
            a = tl.load(X + offs_m * K + k, mask=m_mask, other=0.0)
            b = tl.load(W1 + w_idx * K + k)
            acc += a[:, None] * b[None, :]
        bias = tl.load(B1 + w_idx)
        acc += bias[None, :]
        tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None])
    elif in_l2:
        w_idx = offs_n - N1
        acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for k in range(0, K):
            a = tl.load(X + offs_m * K + k, mask=m_mask, other=0.0)
            b = tl.load(W2 + w_idx * K + k)
            acc += a[:, None] * b[None, :]
        bias = tl.load(B2 + w_idx)
        acc += bias[None, :]
        tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None])
    else:
        is_l1 = offs_n < N1
        w1_idx = offs_n
        w2_idx = offs_n - N1
        acc1 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for k in range(0, K):
            a = tl.load(X + offs_m * K + k, mask=m_mask, other=0.0)
            b1 = tl.load(W1 + w1_idx * K + k, mask=is_l1, other=0.0)
            b2 = tl.load(W2 + w2_idx * K + k, mask=(~is_l1), other=0.0)
            acc1 += a[:, None] * b1[None, :]
            acc2 += a[:, None] * b2[None, :]
        bias1 = tl.load(B1 + w1_idx, mask=is_l1, other=0.0)
        bias2 = tl.load(B2 + w2_idx, mask=(~is_l1), other=0.0)
        acc1 += bias1[None, :]
        acc2 += bias2[None, :]
        acc = tl.where(is_l1[None, :], acc1, acc2)
        tl.store(out_ptrs, acc * 2.0, mask=m_mask[:, None])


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
