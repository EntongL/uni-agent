import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K] (torch Linear weight), load [BN, BK] then transpose
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _cat_add_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N1, N2,
                    BM: tl.constexpr, BN: tl.constexpr):
    # out = cat(x1, x2, dim=1) + cat(x1, x2, dim=1) = 2 * cat(x1, x2, dim=1)
    pid = tl.program_id(0)
    total_n = N1 + N2
    num_n = tl.cdiv(total_n, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < total_n

    # elements where offs_n < N1 come from x1, else from x2
    in_x1 = offs_n < N1
    # column index within the respective source
    col = tl.where(in_x1, offs_n, offs_n - N1)

    x1_val = tl.load(x1_ptr + offs_m[:, None] * N1 + col[None, :],
                     mask=m_mask[:, None] & in_x1[None, :], other=0.0)
    x2_val = tl.load(x2_ptr + offs_m[:, None] * N2 + col[None, :],
                     mask=m_mask[:, None] & (~in_x1)[None, :], other=0.0)
    cat_val = x1_val + x2_val
    result = cat_val + cat_val
    tl.store(out_ptr + offs_m[:, None] * total_n + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim

    def forward(self, x):
        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        M, K = x.shape
        N1 = w1.shape[0]
        N2 = w2.shape[0]

        x1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        x2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM, BN, BK = 16, 16, 32
        grid1 = (tl.cdiv(M, BM) * tl.cdiv(N1, BN),)
        _linear_kernel[grid1](x, w1, b1, x1, M, N1, K,
                              BM=BM, BN=BN, BK=BK)
        grid2 = (tl.cdiv(M, BM) * tl.cdiv(N2, BN),)
        _linear_kernel[grid2](x, w2, b2, x2, M, N2, K,
                              BM=BM, BN=BN, BK=BK)

        total_n = N1 + N2
        out = torch.empty((M, total_n), device=x.device, dtype=x.dtype)
        CBM, CBN = 16, 32
        grid3 = (tl.cdiv(M, CBM) * tl.cdiv(total_n, CBN),)
        _cat_add_kernel[grid3](x1, x2, out, M, N1, N2,
                               BM=CBM, BN=CBN)
        return out
