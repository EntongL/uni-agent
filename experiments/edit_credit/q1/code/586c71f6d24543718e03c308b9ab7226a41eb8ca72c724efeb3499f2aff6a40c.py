import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_newton(val, dtype):
    # Newton iteration solving cos(y) = x for y in [0, pi].
    # tl has cos/sin but not acos/atan; core ops only.
    pi = tl.full((), 3.14159265358979323846, dtype)
    half_pi = tl.full((), 1.57079632679489661923, dtype)
    tiny = tl.full((), 1e-30, dtype)

    # seed: linear map x=1->0, x=-1->pi, i.e. y0 = pi/2 - x.
    y = half_pi - val
    for _ in tl.static_range(8):
        c = tl.cos(y)
        s = tl.sin(y)
        # guard the derivative; sin can be ~0 near endpoints
        denom = tl.where(s >= 0.0, tl.maximum(s, tiny), tl.minimum(s, -tiny))
        y = y - (c - val) / denom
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

        BLOCK_SIZE = 64
        grid = (B, triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _acos_triu_kernel[grid](x, out, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
