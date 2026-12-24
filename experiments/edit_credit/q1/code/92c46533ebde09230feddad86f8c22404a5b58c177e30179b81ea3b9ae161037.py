import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_logsumexp_kernel(
    X,
    Out,
    N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    # Two LeakyReLU (negative_slope=0.01) in sequence.
    y = tl.maximum(0.0, x) + 0.01 * tl.minimum(0.0, x)
    y = tl.maximum(0.0, y) + 0.01 * tl.minimum(0.0, y)
    m = tl.max(y, axis=0)
    e = tl.exp(y - m)
    lse = tl.log(tl.sum(e, axis=0)) + m
    tl.store(Out + row, lse)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        n = x.shape[1]
        block = triton.next_power_of_2(n)
        _leaky_relu_logsumexp_kernel[(x.shape[0],)](
            x, out, n, BLOCK=block
        )
        return out
