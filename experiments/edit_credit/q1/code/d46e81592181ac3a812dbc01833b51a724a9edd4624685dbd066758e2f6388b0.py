import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_cat_add_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    # n-tile fully in linear1 region?
    n_start = pid_n * BN
    n_end = n_start + BN
    in_l1 = n_end <= N1
    in_l2 = n_start >= N1

    if in_l1:
        # W1 (N1, K), out col = n_start + arange
        w_ptrs = W1 + offs_n[:, None] * K + offs_k[None, :]
        b_ptrs = B1 + offs_n
        out_col = offs_n
    elif in_l2:
        # W2 (N2, K), out col = N1 + (n_start - N1) + arange
        w_ptrs = W2 + (offs_n - N1)[:, None] * K + offs_k[None, :]
        b_ptrs = B2 + (offs_n - N1)
        out_col = offs_n
    else:
        # straddles boundary: compute both halves
        # linear1 part: cols [n_start, N1)
        n1_lo = n_start
        n1_hi = N1
        # linear2 part: cols [N1, n_end)
        n2_lo = N1
        n2_hi = n_end

        # ---- linear1 half ----
        offs_n1 = n1_lo + tl.arange(0, BN)
        x_ptrs1 = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs1 = W1 + offs_n1[:, None] * K + offs_k[None, :]
        acc1 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for _ in range(0, K, BK):
            a1 = tl.load(x_ptrs1, mask=m_mask[:, None], other=0.0)
            b1 = tl.load(w_ptrs1)
            acc1 += tl.dot(a1, tl.trans(b1))
            x_ptrs1 += BK
            w_ptrs1 += BK
        bias1 = tl.load(B1 + offs_n1)
        acc1 += bias1[None, :]
        out_ptrs1 = OUT + offs_m[:, None] * (N1 + N2) + offs_n1[None, :]
        tl.store(out_ptrs1, acc1 * 2.0, mask=m_mask[:, None])

        # ---- linear2 half ----
        offs_n2 = n2_lo + tl.arange(0, BN)
        x_ptrs2 = X + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs2 = W2 + (offs_n2 - N1)[:, None] * K + offs_k[None, :]
        acc2 = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for _ in range(0, K, BK):
            a2 = tl.load(x_ptrs2, mask=m_mask[:, None], other=0.0)
            b2 = tl.load(w_ptrs2)
            acc2 += tl.dot(a2, tl.trans(b2))
            x_ptrs2 += BK
            w_ptrs2 += BK
        bias2 = tl.load(B2 + (offs_n2 - N1))
        acc2 += bias2[None, :]
        out_ptrs2 = OUT + offs_m[:, None] * (N1 + N2) + offs_n2[None, :]
        tl.store(out_ptrs2, acc2 * 2.0, mask=m_mask[:, None])
        return

    # single-branch path (in_l1 or in_l2)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptrs)
    acc += bias[None, :]
    out_ptrs = OUT + offs_m[:, None] * (N1 + N2) + out_col[None, :]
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
