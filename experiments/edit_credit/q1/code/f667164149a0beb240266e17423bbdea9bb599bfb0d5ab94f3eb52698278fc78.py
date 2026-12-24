import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_sigmoid_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.sigmoid(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor):
        super().__init__()
        self.input_tensor = input_tensor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = ((n + block - 1) // block,)
        _clone_sigmoid_kernel[grid](x, out, n, BLOCK=block)
        return out
