import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Y, stride_xm, stride_ym, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * stride_xm
    y_base = Y + row * stride_ym

    # First pass: track the running max over the whole row.
    m = float("-inf")
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=float("-inf"))
        m = tl.maximum(m, tl.max(x))

    # Second pass: exp(x - m), accumulate the sum, and write the clone/softmax.
    denom = 0.0
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_base + offs, mask=mask, other=float("-inf"))
        e = tl.exp(x - m)
        tl.store(y_base + offs, e, mask=mask)
        denom += tl.sum(e)

    inv = 1.0 / denom
    # Third pass: normalise the written values in place.
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        e = tl.load(y_base + offs, mask=mask, other=0.0)
        tl.store(y_base + offs, e * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N = x.size(-1)
        flat = x.view(-1, N)
        M = flat.size(0)

        y = torch.empty_like(flat)
        BLOCK_SIZE = min(triton.next_power_of_2(N), 1024)
        _softmax_row_kernel[(M,)](flat, y, flat.stride(0), y.stride(0), N,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return y.view_as(x)
