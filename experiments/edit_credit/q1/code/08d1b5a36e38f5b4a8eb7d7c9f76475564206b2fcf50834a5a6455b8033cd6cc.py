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
    log2x = tl.log2(x)
    n = tl.floor(log2x / 2.0)
    res = tl.fma(n, -2.0, log2x)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_remainder_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
