import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(x, w)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _cat_add_kernel(x1_ptr, x2_ptr, out_ptr,
                     M, N1, N2,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N1 + N2, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < (N1 + N2)

    in1 = offs_n < N1
    val1 = tl.load(x1_ptr + (offs_m[:, None] * N1) + offs_n[None, :],
                   mask=m_mask[:, None] & in1[None, :], other=0.0)
    val2 = tl.load(x2_ptr + (offs_m[:, None] * N2) + (offs_n - N1)[None, :],
                   mask=m_mask[:, None] & (~in1)[None, :], other=0.0)

    val = val1 + val2
    tl.store(out_ptr + (offs_m[:, None] * (N1 + N2)) + offs_n[None, :],
             (val * 2).to(out_ptr.dtype.element_ty),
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
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN),)
        _linear_kernel[grid1](x, w1, b1, x1, M, N1, K,
                              BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        grid2 = (triton.cdiv(M, BM) * triton.cdiv(N2, BN),)
        _linear_kernel[grid2](x, w2, b2, x2, M, N2, K,
                              BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)
        CM, CN = 16, 32
        grid3 = (triton.cdiv(M, CM) * triton.cdiv(N1 + N2, CN),)
        _cat_add_kernel[grid3](x1, x2, out, M, N1, N2,
                               BLOCK_M=CM, BLOCK_N=CN)
        return out
