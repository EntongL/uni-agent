import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.round == numpy.round == banker's rounding (round-half-to-even).
    # Reproduce the IEEE round-to-even exactly using the RNE bit trick so the
    # .5 / -0.5 cases land on the even neighbor identically to torch.
    s = tl.sign(x)
    ax = tl.abs(x)
    f = tl.fmod(ax, 1.0)
    frac2 = tl.fmod(ax * 2.0, 2.0)
    frac2 = tl.where(frac2 < 0, frac2 + 2.0, frac2)
    is_half = (f == 0.5)
    even = (tl.floor(ax) % 2.0) == 0.0
    up = tl.where(is_half, even, (f > 0.5))
    r = tl.floor(ax) + tl.where(up, 1.0, 0.0)
    y = s * r
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y


if __name__ == "__main__":
    import random
    random.seed(0)
    x = torch.randn(256, 256)
    ref = torch.round(torch.clone(x))
    cand = ModelNew()(x)
    assert torch.equal(ref, cand), (ref - cand).abs().max().item()
    print("local round-trip OK, dtype:", cand.dtype, "equal:", torch.equal(ref, cand))
