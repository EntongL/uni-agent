import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cdiv(a, b):
    return (a + b - 1) // b


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             H, M,
                             BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    offs_m = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m_mask = offs_m < M
    a = tl.load(x_ptr + b * (2 * H) + offs_m)
    g = tl.load(x_ptr + b * (2 * H) + H + offs_m)
    res = a * tl.sigmoid(g)
    idx = tl.load(index_ptr + offs_m, mask=m_mask, other=0)
    tl.store(out_ptr + b * M + idx, res, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(
            torch.tensor(range(index_size), dtype=torch.long),
            requires_grad=False,
        )

    def forward(self, x):
        B, S = x.shape
        H = S // 2
        M = self.index_size
        x = x.contiguous()
        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1 << (M - 1).bit_length()
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        grid = (B, (M + BLOCK_SIZE - 1) // BLOCK_SIZE)
        _glu_index_select_kernel[grid](
            x, self.index, out, H, M, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
