import torch
import triton
import triton.language as tl


@triton.jit
def _log_abs_kernel(x_ptr, out_ptr, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < total_elements
    x = tl.load(x_ptr + off, mask=mask)
    res = tl.abs(tl.log(x))
    tl.store(out_ptr + off, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _log_abs_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
