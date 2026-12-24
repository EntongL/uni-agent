import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N

    row = offs // N
    col = offs - row * N

    x_val = tl.load(x_ptr + row, mask=mask)
    y_val = tl.load(y_ptr + col, mask=mask)

    x_s = tl.sigmoid(x_val)
    y_s = tl.sigmoid(y_val)

    base = offs * 2
    tl.store(out_ptr + base, x_s, mask=mask)
    tl.store(out_ptr + base + 1, y_s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        M = x.size(0)
        N = y.size(0)
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((M * N, 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
