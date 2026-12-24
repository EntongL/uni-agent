import torch
import triton
import triton.language as tl


@triton.jit
def _log2_remainder_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    lx = tl.log2(x)
    # fmod(x, 2) via float ops
    fx = tl.fdiv(lx, 2.0)
    n0 = tl.floor(fx)
    fmod = lx - n0 * 2.0
    # remainder: sign follows divisor (positive 2)
    result = fmod
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_remainder_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
