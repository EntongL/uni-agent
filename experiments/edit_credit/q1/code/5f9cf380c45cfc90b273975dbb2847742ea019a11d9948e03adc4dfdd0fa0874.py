import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_newton(val, dtype):
    # Newton iteration solving cos(y) = x for y in [0, pi], core tl ops only.
    half_pi = tl.full((), 1.57079632679489661923, dtype)
    tiny = tl.full((), 1e-12, dtype)
    one = tl.full((), 1.0, dtype)

    y = half_pi - val  # healthy interior seed, |sin| bounded away from 0
    for _ in tl.static_range(5):
        c = tl.cos(y)
        s = tl.sqrt(tl.maximum(one - c * c, tiny))  # y in [0,pi] -> sin>=0
        y = y - (c - val) / s
    return y


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, B, M, N, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    i0 = tl.program_id(1)
    j0 = tl.program_id(2)

    i = i0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    j = j0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    inb = (i < M)[:, None] & (j < N)[None, :]
    xb = x_ptr + b * M * N + i[:, None] * N + j[None, :]

    val = tl.load(xb, mask=inb, other=0.0)
    val = tl.clamp(val, -1.0, 1.0)
    r = _acos_newton(val, val.dtype)
    mask = inb & (i[:, None] <= j[None, :])
    r = tl.where(mask, r, tl.zeros((), val.dtype))

    ob = out_ptr + b * M * N + i[:, None] * N + j[None, :]
    tl.store(ob, r, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            B, M, N = 1, x.shape[0], x.shape[1]
        else:
            B = x.shape[0]
            M, N = x.shape[-2], x.shape[-1]
        out = torch.empty_like(x)

        BLOCK_SIZE = 32
        grid = (B, triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _acos_triu_kernel[grid](x, out, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
