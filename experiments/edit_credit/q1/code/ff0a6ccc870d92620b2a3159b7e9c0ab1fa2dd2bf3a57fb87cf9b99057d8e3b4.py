import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    is_inf = tl.abs(x) == float('inf')
    result = tl.where(is_inf, 1.0, 0.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _isinf_relu_kernel[grid](x, out, n, BLOCK=block)
        return out
