import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # acos(x) = 2 * atan2(sqrt(1 - x), sqrt(1 + x))
    one = tl.zeros([BLOCK_SIZE], dtype=tl.float32) + 1.0
    a = tl.sqrt(tl.maximum(one - x, tl.zeros([BLOCK_SIZE], dtype=tl.float32)))
    b = tl.sqrt(tl.maximum(one + x, tl.zeros([BLOCK_SIZE], dtype=tl.float32)))
    y = 2.0 * tl.atan2(a, b)
    y = tl.maximum(y, tl.zeros([BLOCK_SIZE], dtype=tl.float32))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
