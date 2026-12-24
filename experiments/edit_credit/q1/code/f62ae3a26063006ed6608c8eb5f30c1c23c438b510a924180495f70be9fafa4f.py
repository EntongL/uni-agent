import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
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
    # isin: for each x element, check if any isin_input element equals it
    # isin_input has N elements (in_features)
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int8)
    # Load isin_input in chunks and compare
    for i in range(0, N, BLOCK_N):
        chunk_off = i + tl.arange(0, BLOCK_N)
        chunk_mask = chunk_off < N
        isin_chunk = tl.load(isin_ptr + chunk_off, mask=chunk_mask, other=0.0)
        # compare x (BLOCK_M x BLOCK_N) with isin_chunk (BLOCK_N,)
        # for each x[m, n], check if x[m, n] == isin_chunk[k] for any k
        match = (x[:, :, None] == isin_chunk[None, None, :])
        # match shape: (BLOCK_M, BLOCK_N, BLOCK_N)
        # reduce over last dim: any match
        is_match = tl.max(match.to(tl.int8), axis=2)
        result = tl.maximum(result, is_match)
    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], result.to(tl.int8), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.int8, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 128
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _abs_isin_kernel[(grid,)](x, self.isin_input, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
