import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(x, 0.0)
    e2 = tl.exp(2.0 * x)
    x = (e2 - 1.0) / (e2 + 1.0)
    tl.store(OUT + offsets, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x3 = x.contiguous()
        out3 = out.view(-1)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_tanh_kernel[grid](x3, out3, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 10)]


def get_init_inputs():
    return []
