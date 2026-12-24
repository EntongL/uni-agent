import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)  # scalar learned PReLU weight (num_parameters == 1)
    lx = tl.log(x)
    pos = tl.maximum(lx, 0.0)
    neg = tl.minimum(lx, 0.0)
    result = pos + w * neg
    tl.store(OUT + offsets, result, mask=mask)


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        w = self.prelu.weight
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (_cdiv(n_elements, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x, w, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
