import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_logsumexp_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    # two LeakyReLU with default negative_slope=0.01: apply twice
    slope = 0.01
    x = tl.where(x > 0, x, slope * x)
    x = tl.where(x > 0, x, slope * x)
    # logsumexp along dim=1
    m = tl.max(x, axis=0)
    p = tl.exp(x - m)
    s = tl.sum(p, axis=0)
    result = m + tl.log(s)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = self.input_size
        out = torch.empty((batch, 1), device=x.device, dtype=torch.float32)
        _leaky_relu_logsumexp_kernel[(batch,)](x, out, n, BLOCK=max(16, n))
        return out
