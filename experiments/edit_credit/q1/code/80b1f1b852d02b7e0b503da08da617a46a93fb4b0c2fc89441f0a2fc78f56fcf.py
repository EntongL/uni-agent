import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * M * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    vals = tl.load(x_base + offs, mask=mask, other=float("-inf"))
    row_max = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - row_max)
    denom = tl.sum(exp_vals, axis=0)
    softmax = exp_vals / denom
    sigmoid = 1.0 / (1.0 + tl.exp(-softmax))

    y_base = Y + row * M * N
    tl.store(y_base + offs, sigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, H, W = x.shape
        y = torch.empty_like(x)
        flat_x = x.reshape(M * H, W)
        flat_y = y.reshape(M * H, W)
        rows = M * H

        BLOCK_SIZE = triton.next_power_of_2(W)
        _softmax_sigmoid_kernel[(rows,)](flat_x, flat_y, rows, W, BLOCK_SIZE=BLOCK_SIZE)
        return y
