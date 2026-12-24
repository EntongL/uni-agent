import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one index along dim 0)
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Load the row
    x = tl.load(X_ptr + row_idx * N + cols, mask=mask)

    # Softmax along dim=1 (along the row)
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # Sigmoid
    sigmoid_out = 1.0 / (1.0 + tl.exp(-softmax_out))

    # Store
    tl.store(OUT_ptr + row_idx * N + cols, sigmoid_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sigmoid_kernel[(M,)](x, OUT, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return OUT
