import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rne(x, dtype):
    # Exact IEEE round-to-even (banker's rounding), matching torch.round / numpy.round.
    # Reproduces the half-to-even boundary cases bit-for-bit for fp16/bf16/fp32.
    ax = tl.abs(x)
    f = tl.fmod(ax, 1.0)
    frac2 = tl.fmod(ax * 2.0, 2.0)
    frac2 = tl.where(frac2 < 0, frac2 + 2.0, frac2)
    is_half = (f == 0.5)
    even = (tl.floor(ax) % 2.0) == 0.0
    up = tl.where(is_half, even, (f > 0.5))
    r = tl.floor(ax) + tl.where(up, 1.0, 0.0)
    s = tl.copysign(tl.full((), 1.0, dtype=dtype), x)
    return s * r


@triton.jit
def _round_scalar(x_ptr, y_ptr, dtype):
    x = tl.load(x_ptr)
    y = _rne(x, dtype)
    tl.store(y_ptr, y)


@triton.jit
def _round_block(x_ptr, y_ptr, n_elements, dtype, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = _rne(x, dtype)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return y
        if n_elements == 1:
            _round_scalar[(1,)](x, y, x.dtype)
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_block[grid](x, y, n_elements, x.dtype, BLOCK_SIZE=BLOCK_SIZE)
        return y


if __name__ == "__main__":
    import random
    random.seed(0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(256, 256, dtype=dt)
        x = (x * 8).to(dt)  # spread across integer magnitudes
        ref = torch.round(torch.clone(x))
        cand = ModelNew()(x)
        ok = torch.equal(ref, cand)
        print(dt, "equal:", ok, "maxdiff:", (ref - cand).abs().max().item())
