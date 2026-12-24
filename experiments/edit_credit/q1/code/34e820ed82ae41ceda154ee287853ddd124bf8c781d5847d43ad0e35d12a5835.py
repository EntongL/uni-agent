import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sigmoid(tl.pow(x, 2))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 128
        grid = ((n + block - 1) // block,)
        _pow_sigmoid_kernel[grid](x, out, n, BLOCK=block)
        return out
