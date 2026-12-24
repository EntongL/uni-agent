import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    n_off = tl.arange(0, BLOCK_N)
    x_val = tl.load(x_ptr + row * N + n_off, mask=n_off < N, other=0.0)
    x_val = tl.abs(x_val)
    result = tl.zeros([BLOCK_N], dtype=tl.int8)
    m_off = tl.arange(0, BLOCK_M)
    for m_start in range(0, M, BLOCK_M):
        m_idx = m_start + m_off
        isin_val = tl.load(isin_ptr + m_idx, mask=m_idx < M, other=0.0)
        match = (x_val[:, None] == isin_val[None, :])
        result = tl.where(tl.max(match.to(tl.int8), axis=1) > 0, 1, result)
    tl.store(out_ptr + row * N + n_off, result.to(tl.int8), mask=n_off < N)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        N = x.shape[-1]
        M = self.isin_input.shape[0]
        BLOCK_N = 128
        BLOCK_M = 128
        grid = (x.shape[0],)
        _abs_isin_kernel[grid](x, self.isin_input, out, N, M,
                               BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
