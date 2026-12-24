import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_leakyrelu_kernel(X_ptr, OUT_ptr,
                              N,
                              negative_slope,
                              BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X_ptr + row * N + offs_n, mask=mask, other=float('-inf'))
    # softmax over dim=1 (N)
    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, 0)
    sm = x_exp / x_sum
    # leaky relu
    out = tl.where(sm >= 0, sm, negative_slope * sm)
    tl.store(OUT_ptr + row * N + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.input_size = input_size
        self.negative_slope = negative_slope

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_leakyrelu_kernel[(M,)](
            x, out, N,
            self.negative_slope,
            BLOCK_N=BLOCK_N,
        )
        return out
