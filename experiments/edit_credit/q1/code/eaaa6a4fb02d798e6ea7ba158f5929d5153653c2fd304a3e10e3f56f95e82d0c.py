import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, B, HALF, INDEX_SIZE,
                             BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    b_off = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # GLU splits the last dim in half; left half = cols [0, HALF),
    # right half = cols [HALF, 2*HALF).
    left_off = k_off
    right_off = k_off + HALF

    # index_select on dim 1 with index = range(INDEX_SIZE):
    # out[b, j] = glu_x[b, j] for j in [0, INDEX_SIZE).
    # INDEX_SIZE <= HALF, so valid columns for the left half.
    idx_off = tl.arange(0, BLOCK_K)

    b_mask = b_off < B
    k_mask = k_off < HALF
    idx_mask = idx_off < INDEX_SIZE

    m_bk = b_mask[:, None] & k_mask[None, :]
    x_ptrs = x_ptr + b_off[:, None] * (2 * HALF)
    left = tl.load(x_ptrs + left_off[None, :], mask=m_bk, other=0.0)
    right = tl.load(x_ptrs + right_off[None, :], mask=m_bk, other=0.0)

    glu = left * tl.sigmoid(right)

    # scatter the selected columns (idx == k) into the output.
    # sel is 1-D [BLOCK_K]; broadcast along the batch axis so that
    # out[b, j] = glu[b, j] only when j == k_off (i.e. j == pid_k*BLOCK_K + idx).
    m_sel = b_mask[:, None] & idx_mask[None, :]
    sel = idx_off == k_off  # 1-D [BLOCK_K]
    val = tl.where(sel[None, :], glu, 0.0)

    out_ptrs = out_ptr + b_off[:, None] * INDEX_SIZE + idx_off[None, :]
    tl.store(out_ptrs, val, mask=m_sel)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        HALF = C // 2
        INDEX_SIZE = self.index_size

        out = torch.empty((B, INDEX_SIZE), dtype=x.dtype, device=x.device)

        BLOCK_B = 64
        BLOCK_K = 128

        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(HALF, BLOCK_K))
        _glu_index_select_kernel[grid](x, out, B, HALF, INDEX_SIZE,
                                       BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K)
        return out
