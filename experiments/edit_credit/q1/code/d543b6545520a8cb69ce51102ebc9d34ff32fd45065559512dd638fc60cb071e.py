import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X_ptr, Y_ptr,
                batch_size, half,
                BLOCK_SIZE: tl.constexpr):
    # Compute the nn.GLU(dim=1) activation entirely in Triton.
    #
    #   y[r, j] = x[r, j] * sigmoid(x[r, j + half])
    #
    # X: [batch, 2*half] row-major, Y: [batch, half] row-major.
    #
    # A 2D (m, n) tile gathers both GLU partners for each output element,
    # fuses first * sigmoid(second) in-register, and stores the result.
    # No index/gather lookup is performed in this kernel.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < batch_size
    mask_n = offs_n < half
    mask = mask_m[:, None] & mask_n[None, :]

    x_offs = offs_m[:, None] * (2 * half) + offs_n[None, :]

    x_a = tl.load(X_ptr + x_offs, mask=mask, other=0.0)
    x_b = tl.load(X_ptr + x_offs + half, mask=mask, other=0.0)

    y = x_a * tl.sigmoid(x_b)

    y_offs = offs_m[:, None] * half + offs_n[None, :]
    tl.store(Y_ptr + y_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        batch_size = x.shape[0]
        half = self.half
        index_size = self.index_size
        y = torch.empty((batch_size, half), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(batch_size, BLOCK_SIZE), triton.cdiv(half, BLOCK_SIZE))
        _glu_kernel[grid](x, y, batch_size, half, BLOCK_SIZE=BLOCK_SIZE)

        # Apply the index_select over dim 1 exactly as the reference does.
        out = torch.index_select(y, 1, torch.arange(index_size, device=x.device))
        return out
