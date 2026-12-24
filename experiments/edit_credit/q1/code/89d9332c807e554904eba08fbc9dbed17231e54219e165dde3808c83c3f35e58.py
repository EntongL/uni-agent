import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(x > 0, x, 0.01 * x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _logsumexp_kernel(X, Out, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    x = tl.load(X + row * C + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    res = m + tl.log(s)
    tl.store(Out + row, res)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_size, output_size):
        super().__init__()
        self.num_layers = num_layers
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK1 = 1024
        grid1 = (triton.cdiv(n, BLOCK1),)
        buf1 = torch.empty_like(x)
        _leaky_relu_kernel[grid1](x, buf1, n, BLOCK=BLOCK1)
        buf2 = torch.empty_like(x)
        _leaky_relu_kernel[grid1](buf1, buf2, n, BLOCK=BLOCK1)

        c = buf2.shape[1]
        BLOCK2 = triton.next_power_of_2(c)
        out = torch.empty(buf2.shape[0], 1, device=buf2.device, dtype=buf2.dtype)
        _logsumexp_kernel[(buf2.shape[0],)](buf2, out, c, BLOCK=BLOCK2)
        return out
