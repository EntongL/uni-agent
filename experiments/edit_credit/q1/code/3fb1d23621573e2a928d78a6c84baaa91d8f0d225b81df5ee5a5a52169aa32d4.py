import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_ne_kernel(x1_ptr, x2_ptr, test_values_ptr, out_ptr,
                     M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_off = m_start + tl.arange(0, BLOCK_M)
    n_off = n_start + tl.arange(0, BLOCK_N)
    m_mask = m_off < M
    n_mask = n_off < N

    x1 = tl.load(x1_ptr + m_off[:, None] * N + n_off[None, :],
                 mask=m_mask[:, None] & n_mask[None, :], other=0)

    # isin: for each x1 element, check if it appears in x2
    found = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int1)
    for k_start in range(0, K, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        x2 = tl.load(x2_ptr + k_off, mask=k_mask, other=0)
        match = (x1[:, :, None] == x2[None, None, :])
        found = found | tl.max(match.to(tl.int1), axis=2)

    tv = tl.load(test_values_ptr + n_off, mask=n_mask, other=0)
    result = (found.to(tl.int32) != tv[None, :])

    out = tl.where(m_mask[:, None] & n_mask[None, :], result, 0)
    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_shape_1, input_shape_2, test_values_shape):
        super().__init__()
        self.test_values = nn.Parameter(torch.randn(test_values_shape))

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        M, N = x1.shape
        K = x2.shape[0]
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 128
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _isin_ne_kernel[grid](
            x1, x2, self.test_values, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
