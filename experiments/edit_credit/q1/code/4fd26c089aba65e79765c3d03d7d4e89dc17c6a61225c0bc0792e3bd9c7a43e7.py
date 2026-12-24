import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_softplus_kernel(x, index, out,
                                  M, N, K,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    row_offsets = row_start + tl.arange(0, BLOCK_M)
    col_offsets = col_start + tl.arange(0, BLOCK_N)

    row_mask = row_offsets < M
    col_mask = col_offsets < N

    # load index values for these output columns
    idx = tl.load(index + col_offsets, mask=col_mask, other=0)

    # x is (M, K); we want out[m, n] = softplus(x[m, index[n]])
    base = x + row_offsets[:, None] * K + idx[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    vals = tl.load(base, mask=mask, other=0)
    # softplus
    vals = tl.math.log1p(tl.exp(vals))
    out_ptr = out + row_offsets[:, None] * N + col_offsets[None, :]
    tl.store(out_ptr, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_size):
        super().__init__()
        self.index_size = index_size

    def forward(self, x, index):
        M, K = x.shape
        N = index.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _index_select_softplus_kernel[grid](x, index, out, M, N, K,
                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
