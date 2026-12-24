import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_index_select_kernel(X, IDX, OUT,
                                  M, N, S,
                                  BM: tl.constexpr, BN: tl.constexpr):
    row0 = tl.program_id(0) * BM
    col0 = tl.program_id(1) * BN
    rows = row0 + tl.arange(0, BM)
    cols = col0 + tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < S
    mask = row_mask[:, None] & col_mask[None, :]
    idxv = tl.load(IDX + cols, mask=col_mask, other=0)
    vp = tl.load(X + rows[:, None] * N + idxv[None, :], mask=mask, other=0.)
    soft = tl.log(1.0 + tl.exp(vp))
    tl.store(OUT + rows[:, None] * S + cols[None, :], soft, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_dim):
        super().__init__()

    def forward(self, x, index_tensor):
        x = x.contiguous()
        M, N = x.shape
        idx_c = index_tensor.contiguous()
        S = idx_c.numel()
        OUT = torch.empty((M, S), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(S, BN))
        _softplus_index_select_kernel[grid](x, idx_c, OUT, M, N, S, BM=BM, BN=BN)
        return OUT
