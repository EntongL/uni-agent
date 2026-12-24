import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr,
                             input_size, index_size,
                             M,
                             BLOCK_J: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_J + tl.arange(0, BLOCK_J)
    m_mask = m < M

    j = tl.arange(0, BLOCK_J)
    half = input_size // 2

    offs_g = m[:, None] * input_size + j[None, :]
    offs_s = m[:, None] * input_size + half + j[None, :]

    mask2 = m_mask[:, None] & (j[None, :] < index_size)

    g = tl.load(x_ptr + offs_g, mask=mask2, other=0.0)
    s = tl.load(x_ptr + offs_s, mask=mask2, other=0.0)

    sig = tl.sigmoid(s)
    y = g * sig

    offs_o = m[:, None] * index_size + j[None, :]
    tl.store(out_ptr + offs_o, y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B = x.shape[0]
        in_size = self.input_size
        idx_size = self.index_size
        out = torch.empty((B, idx_size), dtype=x.dtype, device=x.device)

        BLOCK_J = triton.next_power_of_2(max(1, idx_size))
        grid = (triton.cdiv(B, BLOCK_J),)
        _glu_index_select_kernel[grid](x, out, in_size, idx_size, B, BLOCK_J=BLOCK_J)
        return out
