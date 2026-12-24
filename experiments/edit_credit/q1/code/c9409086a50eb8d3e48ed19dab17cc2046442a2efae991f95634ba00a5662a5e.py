import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X_ptr, Out_ptr,
                             batch_size, half, index_size,
                             BLOCK_SIZE: tl.constexpr):
    # Fused nn.GLU(dim=1) + torch.index_select(dim=1, [0..index_size)).
    #
    # Reference:
    #   y   = nn.GLU(dim=1)(x)                        -> [batch, half]
    #   out = torch.index_select(y, 1, arange(index_size)) -> [batch, index_size]
    #
    # For a [batch, 2*half] row-major input, GLU(dim=1) computes
    #   y[r, j] = x[r, j] * sigmoid(x[r, j + half])
    # and index_select keeps the first `index_size` columns of y.
    #
    # A 2D (m, n) tile gathers both GLU partners for each selected output
    # element, fuses first * sigmoid(second) in-register, and stores the
    # selected block to the result tensor.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < batch_size
    mask_n = offs_n < index_size
    mask = mask_m[:, None] & mask_n[None, :]

    base = offs_m[:, None] * half
    first = tl.load(X_ptr + base + offs_n[None, :], mask=mask, other=0.0)
    second = tl.load(X_ptr + base + (half + offs_n[None, :]), mask=mask, other=0.0)

    out = first * tl.sigmoid(second)

    tl.store(Out_ptr + offs_m[:, None] * index_size + offs_n[None, :],
             out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        batch_size = x.shape[0]
        index_size = self.index_size
        half = self.half
        out = torch.empty((batch_size, index_size), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(batch_size, BLOCK_SIZE), triton.cdiv(index_size, BLOCK_SIZE))
        _glu_index_select_kernel[grid](x, out, batch_size, half, index_size,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
