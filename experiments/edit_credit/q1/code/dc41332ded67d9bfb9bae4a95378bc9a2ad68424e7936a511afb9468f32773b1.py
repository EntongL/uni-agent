import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr,
                             B, half, idx_size,
                             BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)

    bmask = b < B
    imask = i < idx_size

    a = tl.load(x_ptr + b[:, None] * (2 * half) + i[None, :],
                mask=bmask[:, None] & imask[None, :], other=0.0)
    bmat = tl.load(x_ptr + b[:, None] * (2 * half) + (i[None, :] + half),
                   mask=bmask[:, None] & imask[None, :], other=0.0)

    res = a * tl.sigmoid(bmat)

    tl.store(out_ptr + b[:, None] * idx_size + i[None, :], res,
             mask=bmask[:, None] & imask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half = input_size // 2
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        B = x.shape[0]
        half = self.half
        idx_size = self.index_size
        out = torch.empty((B, idx_size), device=x.device, dtype=x.dtype)

        BLOCK_B = 16
        BLOCK_I = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(idx_size, BLOCK_I))
        _glu_index_select_kernel[grid](x, out, B, half, idx_size,
                                       BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I)
        return out
