import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y,
                    s0, s1, s2, s3, s4, s5, s6, s7,
                    DIM, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    if DIM == 0:
        base = row * s0
        step = s1
    elif DIM == 1:
        base = (row // N) * s0
        step = s1
    elif DIM == 2:
        r = row // (N * N)
        c = (row // N) % N
        base = r * s0 + c * s1
        step = s2
    elif DIM == 3:
        r = row // (N * N * N)
        c = (row // (N * N)) % N
        d = (row // N) % N
        base = r * s0 + c * s1 + d * s2
        step = s3
    elif DIM == 4:
        r = row // (N * N * N * N)
        c = (row // (N * N * N)) % N
        d = (row // (N * N)) % N
        e = (row // N) % N
        base = r * s0 + c * s1 + d * s2 + e * s3
        step = s4
    elif DIM == 5:
        r = row // (N * N * N * N * N)
        c = (row // (N * N * N * N)) % N
        d = (row // (N * N * N)) % N
        e = (row // (N * N)) % N
        f = (row // N) % N
        base = r * s0 + c * s1 + d * s2 + e * s3 + f * s4
        step = s5
    elif DIM == 6:
        r = row // (N * N * N * N * N * N)
        c = (row // (N * N * N * N * N)) % N
        d = (row // (N * N * N * N)) % N
        e = (row // (N * N * N)) % N
        f = (row // (N * N)) % N
        g = (row // N) % N
        base = r * s0 + c * s1 + d * s2 + e * s3 + f * s4 + g * s5
        step = s6
    else:
        r = row // (N * N * N * N * N * N * N)
        c = (row // (N * N * N * N * N * N)) % N
        d = (row // (N * N * N * N * N)) % N
        e = (row // (N * N * N * N)) % N
        f = (row // (N * N * N)) % N
        g = (row // (N * N)) % N
        h = (row // N) % N
        base = r * s0 + c * s1 + d * s2 + e * s3 + f * s4 + g * s5 + h * s6
        step = s7

    ptr = X + base + offs * step
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shift = tl.where(mask, x - x_max, float('-inf'))
    exp = tl.exp(x_shift)
    exp_sum = tl.sum(exp, axis=0)
    y = exp / exp_sum
    tl.store(Y + base + offs * step, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        ndim = x.dim()
        N = x.shape[dim]
        rows = x.numel() // N

        strides = list(x.stride())
        while len(strides) < 8:
            strides.append(1)

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(rows,)](
            x, out,
            strides[0], strides[1], strides[2], strides[3],
            strides[4], strides[5], strides[6], strides[7],
            dim, N, BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
