import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_sigmoid_kernel(X_ptr, OUT_ptr, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_row = tl.load(X_ptr + pid_m * N + cols, mask=mask, other=float('-inf'))

    # Softmax along N dimension
    x_max = tl.max(x_row, axis=0)
    x_shifted = x_row - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_val = x_exp / x_sum

    # Sigmoid
    result = 1.0 / (1.0 + tl.exp(-softmax_val))

    tl.store(OUT_ptr + pid_m * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        N = x_shape[-1]
        M = x.numel() // N
        x_2d = x.view(M, N)
        out_2d = torch.empty_like(x_2d)
        BLOCK_N = triton.next_power_of_2(N)
        _fused_softmax_sigmoid_kernel[(M,)](x_2d, out_2d, N, BLOCK_N=BLOCK_N)
        return out_2d.view(x_shape)
