import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_leakyrelu_kernel(X_ptr, Y_ptr,
                              M, N,
                              negative_slope,
                              BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X_ptr + row * N + offs_n, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum
    # LeakyReLU: x if x > 0 else negative_slope * x
    leaky_out = tl.where(softmax_out > 0, softmax_out, negative_slope * softmax_out)
    tl.store(Y_ptr + row * N + offs_n, leaky_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_leakyrelu_kernel[(M,)](
            x, y, M, N,
            self.negative_slope,
            BLOCK_N=BLOCK_N,
        )
        return y
