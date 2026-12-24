import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    vals = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    row_max = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - row_max)
    denom = tl.sum(exp_vals, axis=0)
    softmax = exp_vals / denom
    sigmoid = 1.0 / (1.0 + tl.exp(-softmax))

    tl.store(Y + row * N + offs, sigmoid, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        rows = 1
        for d in shape[:-1]:
            rows = rows * d
        N = shape[-1]

        x2 = x.reshape(rows, N).contiguous()
        y = torch.empty((rows, N), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_sigmoid_kernel[(rows,)](x2, y, N, BLOCK_SIZE=BLOCK_SIZE)

        return y.reshape(shape)
