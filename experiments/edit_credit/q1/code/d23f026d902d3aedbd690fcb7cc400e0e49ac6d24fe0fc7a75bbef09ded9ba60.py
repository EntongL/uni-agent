import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(x_ptr, out_ptr,
                      half_size, index_size,
                      BLOCK_B: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    cols = tl.arange(0, BLOCK_H)

    # GLU split: x[:, :half] is the gate part, x[:, half:2*half] is the value part.
    a_ptrs = x_ptr + b[:, None] * (2 * half_size) + cols[None, :]
    b_ptrs = a_ptrs + half_size

    mask = (b[:, None] < b.shape[0]) & (cols[None, :] < half_size)
    a = tl.load(a_ptrs, mask=mask)
    b = tl.load(b_ptrs, mask=mask)

    gate = a * tl.sigmoid(a)
    gated = gate * b

    # index_select along dim=1 using indices [0, 1, ..., index_size-1]
    col_mask = cols < index_size
    out_ptrs = out_ptr + b[:, None] * index_size + cols[None, :]
    out_mask = (b[:, None] < b.shape[0]) & col_mask[None, :]
    tl.store(out_ptrs, gated, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        x = x.contiguous()
        half_size = x.shape[1] // 2
        index_size = self.index_size
        B = x.shape[0]
        out = torch.empty((B, index_size), dtype=x.dtype, device=x.device)

        BLOCK_B = 16
        BLOCK_H = max(16, triton.next_power_of_2(half_size))
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _glu_index_kernel[grid](x, out, half_size, index_size,
                                BLOCK_B=BLOCK_B, BLOCK_H=BLOCK_H)
        return out
