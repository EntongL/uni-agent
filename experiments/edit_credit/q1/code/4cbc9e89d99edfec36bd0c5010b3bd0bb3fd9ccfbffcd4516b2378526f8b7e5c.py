import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_addcmul_kernel(input_ptr, weight_ptr, bias_ptr, out_ptr,
                             N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(input_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    softmax = exp / tl.sum(exp, axis=0)
    w = tl.load(weight_ptr + row * N + cols, mask=mask, other=0.0)
    b = tl.load(bias_ptr + row * N + cols, mask=mask, other=0.0)
    result = softmax + w * b
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, input_shape, weight_shape, bias_shape):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, input):
        out = torch.empty_like(input)
        N = input.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_addcmul_kernel[(input.shape[0],)](
            input, self.weight, self.bias, out, N,
            BLOCK_N=BLOCK_N,
        )
        return out
