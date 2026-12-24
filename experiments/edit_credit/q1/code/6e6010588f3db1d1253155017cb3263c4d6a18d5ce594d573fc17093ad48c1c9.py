import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    n_cols = tl.cdiv(N, BLOCK_N)
    row = pid // n_cols
    col = pid % n_cols
    n_off = col * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N
    x = tl.load(x_ptr + row * N + n_off, mask=n_mask, other=0.0)
    x = tl.abs(x)
    # isin: for each x element, check if any isin_input element equals it
    # isin_input has M elements
    result = tl.zeros([BLOCK_N], dtype=tl.int32)
    m_off = tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    isin_vals = tl.load(isin_ptr + m_off, mask=m_mask, other=0.0)
    # compare x (BLOCK_N) against isin_vals (BLOCK_M)
    # x_expanded: [BLOCK_N, 1], isin_expanded: [1, BLOCK_M]
    match = (x[:, None] == isin_vals[None, :]).to(tl.int32)
    result = tl.max(match, axis=1)
    tl.store(out_ptr + row * N + n_off, result != 0, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.shape[1]
        M = self.isin_input.shape[0]
        BLOCK_N = 128
        BLOCK_M = 128
        grid = (x.shape[0] * tl.cdiv(N, BLOCK_N),)
        _abs_isin_kernel[grid](x, self.isin_input, out, N, M,
                               BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
