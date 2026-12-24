import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.full([1], 1.0, dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=1.0)
        block_prod = tl.reduce(vals, 0, lambda a, b: a * b)
        acc = acc * block_prod
    inf = tl.full([1], float('inf'), dtype=tl.float32)
    result = (acc == inf) | (acc == -inf)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows,), dtype=torch.bool, device=x.device)
        BLOCK_N = 512
        grid = (rows,)
        _prod_isinf_kernel[grid](x, out, cols, BLOCK_N=BLOCK_N)
        return out
