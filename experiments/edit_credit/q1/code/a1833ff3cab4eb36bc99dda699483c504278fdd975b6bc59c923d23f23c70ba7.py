import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            M, N,
                            BLOCK_N: tl.constexpr):
    # Each program handles one row (one m index)
    pid_m = tl.program_id(0)

    # Load the entire row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = tl.load(X_ptr + pid_m * N + cols, mask=mask)

    # Softmax along dim=1 (the N dimension)
    x_max = tl.max(x_row, axis=0)
    x_exp = tl.exp(x_row - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # Sigmoid
    sigmoid_out = 1.0 / (1.0 + tl.exp(-softmax_out))

    tl.store(OUT_ptr + pid_m * N + cols, sigmoid_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        # Flatten to 2D: (M, N) where N is the last dim (softmax dim)
        N = x_shape[-1]
        M = x.numel() // N
        x_2d = x.reshape(M, N)

        out = torch.empty_like(x_2d)

        # Next power of 2 for BLOCK_N
        BLOCK_N = triton.next_power_of_2(N)

        _softmax_sigmoid_kernel[(M,)](
            x_2d, out,
            M, N,
            BLOCK_N=BLOCK_N,
        )

        return out.reshape(x_shape)
