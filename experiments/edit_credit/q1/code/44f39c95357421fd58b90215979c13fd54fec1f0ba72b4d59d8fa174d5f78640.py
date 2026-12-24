import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, idx_ptr, out_ptr,
                             input_size, index_size,
                             M,
                             BLOCK_M: tl.constexpr,
                             BLOCK_J: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    jj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    m_mask = m < M
    jj_mask = jj < index_size
    mask2 = m_mask[:, None] & jj_mask[None, :]

    half = input_size // 2

    # Gather the selected feature columns through the (learnable) index vector,
    # matching torch.index_select(GLU(x), 1, self.index).
    idx = tl.load(idx_ptr + jj, mask=jj_mask, other=0)

    offs_g = m[:, None] * input_size + idx[None, :]
    offs_s = m[:, None] * input_size + half + idx[None, :]

    g = tl.load(x_ptr + offs_g, mask=mask2, other=0.0)
    s = tl.load(x_ptr + offs_s, mask=mask2, other=0.0)

    y = g * tl.sigmoid(s)

    offs_o = m[:, None] * index_size + jj[None, :]
    tl.store(out_ptr + offs_o, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        B = x.shape[0]
        in_size = self.input_size
        idx_size = self.index_size
        idx = self.index

        out = x.new_zeros(B, idx_size)

        BLOCK_M = 32
        BLOCK_J = triton.next_power_of_2(max(1, idx_size))
        grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(idx_size, BLOCK_J))
        _glu_index_select_kernel[grid](x, idx, out, in_size, idx_size, B,
                                       BLOCK_M=BLOCK_M, BLOCK_J=BLOCK_J)

        return out
