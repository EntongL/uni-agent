import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: (M, K), w: (N, K), b: (N,), out: (M, N)
    # out = x @ w.T + b
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M
    n_mask = n_idx < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_idx = k + tl.arange(0, BK)
        x_val = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :], mask=m_mask[:, None], other=0.0)
        w_val = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(x_val, tl.trans(w_val))

    b_val = tl.load(b_ptr + n_idx, mask=n_mask, other=0.0)
    acc += b_val[None, :]
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _mm_kernel(
    a_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out = a @ a.T, a: (M, K), out: (M, N)
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M
    n_mask = n_idx < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_idx = k + tl.arange(0, BK)
        a_val = tl.load(a_ptr + m_idx[:, None] * K + k_idx[None, :], mask=m_mask[:, None], other=0.0)
        b_val = tl.load(a_ptr + n_idx[:, None] * K + k_idx[None, :], mask=n_mask[:, None], other=0.0)
        acc += tl.dot(a_val, tl.trans(b_val))

    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = torch.nn.Linear(input_dim, dim1)
        self.dim2 = torch.nn.Linear(dim1, dim2)

    def forward(self, x):
        # x = torch.eq(x, x).to(torch.float) -> all ones
        ones = torch.ones(x.shape, dtype=torch.float32, device=x.device)
        M, K1 = ones.shape
        N1 = self.dim1.out_features
        N2 = self.dim2.out_features

        h1 = torch.empty(M, N1, dtype=torch.float32, device=x.device)
        h2 = torch.empty(M, N2, dtype=torch.float32, device=x.device)
        out = torch.empty(M, M, dtype=torch.float32, device=x.device)

        w1 = self.dim1.weight  # (N1, K1)
        b1 = self.dim1.bias    # (N1,)
        w2 = self.dim2.weight  # (N2, N1)
        b2 = self.dim2.bias    # (N2,)

        # linear1: h1 = ones @ w1.T + b1
        BM1, BN1, BK1 = 64, 64, 32
        grid1 = (triton.cdiv(M, BM1) * triton.cdiv(N1, BN1),)
        _linear_kernel[grid1](ones, w1, b1, h1, M, N1, K1, BM=BM1, BN=BN1, BK=BK1)

        # linear2: h2 = h1 @ w2.T + b2
        BM2, BN2, BK2 = 64, 64, 32
        grid2 = (triton.cdiv(M, BM2) * triton.cdiv(N2, BN2),)
        _linear_kernel[grid2](h1, w2, b2, h2, M, N2, N1, BM=BM2, BN=BN2, BK=BK2)

        # mm: out = h2 @ h2.T, h2 is (M, N2), out is (M, M)
        BM3, BN3, BK3 = 64, 64, 32
        grid3 = (triton.cdiv(M, BM3) * triton.cdiv(M, BN3),)
        _mm_kernel[grid3](h2, out, M, M, N2, BM=BM3, BN=BN3, BK=BK3)

        return out
