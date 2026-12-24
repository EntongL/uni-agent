import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem2_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    l2 = tl.log2(x)
    # remainder(l2, 2) == (l2 - floor(l2 % 2)) % 2, valid for any finite l2 > 0
    # since 2 is a power of two, floor is exact in fp32.
    r = l2 % 2.0
    f = tl.floor(r)
    rem = (r - f + 2.0) % 2.0
    tl.store(Y + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log2_rem2_kernel[grid](x_flat, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
