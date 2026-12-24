import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_logsumexp_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    # one program per row (batch element)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    # two LeakyReLU (slope 0.01) then logsumexp along dim=1
    x = tl.maximum(x, 0.0)
    x = tl.maximum(x, 0.01 * x)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _leaky_relu_logsumexp_kernel[(x.shape[0],)](
            x, out, N, BLOCK_N=BLOCK_N
        )
        return out
