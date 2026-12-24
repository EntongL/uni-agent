import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + row * N + offs
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    # guard against an entirely masked / -inf row
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    e_sum = tl.where(e_sum == 0.0, 1.0, e_sum)
    y = e / e_sum

    out_ptr = Out + row * N + offs
    tl.store(out_ptr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        N = x.shape[-1]
        M = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
