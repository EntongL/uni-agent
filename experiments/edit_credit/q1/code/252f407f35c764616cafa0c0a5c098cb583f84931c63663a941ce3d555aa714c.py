import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_ISIN: tl.constexpr):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_off < M
    n_mask = n_off < N
    x = tl.load(x_ptr + m_off[:, None] * N + n_off[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    x = tl.abs(x)
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int8)
    for i in range(0, N, BLOCK_ISIN):
        isin_off = i + tl.arange(0, BLOCK_ISIN)
        isin_mask = isin_off < N
        isin_chunk = tl.load(isin_ptr + isin_off, mask=isin_mask, other=0.0)
        match = (x[:, :, None] == isin_chunk[None, None, :])
        is_match = tl.max(match.to(tl.int8), axis=2)
        result = tl.maximum(result, is_match)
    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_M = 4
        BLOCK_N = 16
        BLOCK_ISIN = 16
        grid_size = ((M + BLOCK_M - 1) // BLOCK_M) * ((N + BLOCK_N - 1) // BLOCK_N)
        _abs_isin_kernel[(grid_size, 1, 1)](x, self.isin_input, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_ISIN=BLOCK_ISIN)
        return out
