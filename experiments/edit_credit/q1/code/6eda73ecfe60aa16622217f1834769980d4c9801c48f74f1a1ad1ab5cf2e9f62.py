import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_leakyrelu_kernel(X_ptr, OUT_ptr,
                              M, N,
                              negative_slope,
                              BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load with -inf for out-of-bounds so they don't affect softmax
    x = tl.load(X_ptr + row * N + cols, mask=mask, other=float('-inf'))

    # Softmax over dim=1 (columns)
    x_max = tl.max(x, axis=0)
    x_exp = tl.exp(x - x_max)
    # Masked positions have exp(-inf - x_max) = 0, so they don't contribute to sum
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # LeakyReLU
    result = tl.where(softmax_out > 0, softmax_out, softmax_out * negative_slope)

    tl.store(OUT_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, negative_slope):
        super().__init__()
        self.input_size = input_size
        self.negative_slope = negative_slope

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        out = torch.empty_like(x)
        _softmax_leakyrelu_kernel[(M,)](
            x, out,
            M, N,
            self.negative_slope,
            BLOCK_N=BLOCK_N,
        )
        return out
