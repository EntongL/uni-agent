import torch
import triton
import triton.language as tl


@triton.jit
def kernel(x_ptr, y_ptr, N, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    y_row = y_ptr + row * N
    acc = tl.zeros((), dtype=tl.float32)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        value = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
        acc += tl.sum(value, axis=0)
    mean = acc / N
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        value = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
        tl.store(y_row + offs, (value - mean).to(tl.float16), mask=mask)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        m, n = x.shape
        y = torch.empty_like(x)
        block = 1024
        kernel[(m,)](x, y, n, triton.cdiv(n, block), BLOCK=block)
        return y
