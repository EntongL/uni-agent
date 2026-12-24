import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_div2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x) * 0.5
    tl.store(OUT + offs, y, mask=mask)


def _tanh_div2(x):
    # Real Triton elementwise kernel: y = tanh(x) / 2, in-place on a copy.
    y = x.clone()
    n = x.numel()
    BLOCK_SIZE = 128
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _tanh_div2_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.tanh = torch.tanh
        self.div = lambda x, y: x / y
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.input_layer(x)
        x = _tanh_div2(x)
        x = self.output_layer(x)
        return x
