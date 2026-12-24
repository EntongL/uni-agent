import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_index_select_kernel(X, IDX, OUT,
                                  M, K, S,
                                  BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    s_cols = tl.arange(0, BLOCK_S)

    idx_vec = tl.load(IDX + s_cols)  # shape [BLOCK_S]

    # rows_mask over M, cols_mask over S
    row_mask = rows < M
    col_mask_idx_valid = True  # IDX length equals S exactly; padded block handled below

    # Load x rows: shape [BLOCK_M, 1] broadcast
    x_ptrs = X + rows[:, None] * K + idx_vec[None, :]
    xmask = row_mask[:, None] & (s_cols[None, :] < S)
    x = tl.load(x_ptrs, mask=xmask, other=0.0)

    sp = tl.log(1.0 + tl.exp(x))  # softplus base eps/beta default: log(1+exp(x)) beta=1 threshold irrelevant for small x

    out_ptrs = OUT + rows[:, None] * S + s_cols[None, :]
    tl.store(out_ptrs, sp, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, index_dim):
        super().__init__()
        self.input_size = input_size
        self.index_dim = index_dim

    def forward(self, x, index_tensor):
        M, K = x.shape
        idx = index_tensor.to(device=x.device)
        S = idx.numel()
        out = torch.empty((M, S), device=x.device, dtype=x.dtype)

        BLOCK_M = min(32, triton.next_power_of_2(M))
        BLOCK_S = max(triton.next_power_of_2(S), 2)
        grid = (triton.cdiv(M, BLOCK_M),)
        _softplus_index_select_kernel[grid](x, idx, out, M, K, S,
                                            BLOCK_M=BLOCK_M, BLOCK_S=BLOCK_S)
        return out
