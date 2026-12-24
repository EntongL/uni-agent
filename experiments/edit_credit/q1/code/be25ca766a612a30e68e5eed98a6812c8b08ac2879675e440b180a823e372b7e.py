import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _affine_normalize_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Elementwise affine transform: out = (x - a) * b
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)

    res = (x - a) * b
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _affine_normalize_kernel[grid](
            x, self.a, self.b, out, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
