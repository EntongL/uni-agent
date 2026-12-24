import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_kernel(X_ptr, Y_ptr, DIFF_ptr,
                total_elements,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements

    x_val = tl.load(X_ptr + offs, mask=mask)
    y_val = tl.load(Y_ptr + offs, mask=mask)
    diff = x_val - y_val
    tl.store(DIFF_ptr + offs, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, boundaries_shape):
        super().__init__()
        self.boundaries = nn.Parameter(torch.randn(boundaries_shape))

    def forward(self, x, y):
        M, N = x.shape
        total = M * N

        x_flat = x.contiguous().view(-1)
        y_flat = y.contiguous().view(-1)
        diff_flat = torch.empty(total, dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _sub_kernel[grid](
            x_flat, y_flat, diff_flat,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        diff = diff_flat.view(M, N)
        result = torch.bucketize(diff, self.boundaries)
        return result
