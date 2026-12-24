import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr,
                batch_size, half_size,
                BLOCK_B: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    cols = tl.arange(0, BLOCK_H)

    # GLU(dim=1): left half = gate (x * sigmoid(x)), right half = value (x * sigmoid(x)).
    # output[:, k] = x[:, k] * sigmoid(x[:, k]) * x[:, half + k]
    a_ptrs = x_ptr + row[:, None] * (2 * half_size) + cols[None, :]
    val_ptrs = a_ptrs + half_size

    mask = (row[:, None] < batch_size) & (cols[None, :] < half_size)
    a = tl.load(a_ptrs, mask=mask)
    val = tl.load(val_ptrs, mask=mask)

    gated = a * tl.sigmoid(a) * val  # [BLOCK_B, BLOCK_H]

    # index_select(x, 1, [0..index_size-1]) == the left half of the GLU output.
    out_ptrs = out_ptr + row[:, None] * half_size + cols[None, :]
    tl.store(out_ptrs, gated, mask=mask)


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
        B = x.shape[0]

        try:
            idx = self.index
            index_size = idx.shape[0]
        except Exception:
            index_size = half_size

        out = torch.empty((B, index_size), dtype=x.dtype, device=x.device)

        BLOCK_B = 16
        BLOCK_H = max(16, triton.next_power_of_2(half_size))
        grid = ((B + BLOCK_B - 1) // BLOCK_B,)
        _glu_kernel[grid](x, out, B, half_size,
                          BLOCK_B=BLOCK_B, BLOCK_H=BLOCK_H)
        return out
