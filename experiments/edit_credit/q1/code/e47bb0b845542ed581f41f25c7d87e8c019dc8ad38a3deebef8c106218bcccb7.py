import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_softmax_kernel(x_ptr, out_ptr, N, maximum_value, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.maximum(x, maximum_value)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, maximum_value):
        super().__init__()
        self.input_size = input_size
        self.maximum_value = maximum_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_size]
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _maximum_softmax_kernel[grid](
            x, out, N, self.maximum_value, BLOCK_N=BLOCK_N,
        )
        return out
