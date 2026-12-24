import torch
import triton
import triton.language as tl


@triton.jit
def _div_rem_kernel(x_ptr, out_ptr, denominator, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    d = tl.full((), denominator, dtype=x.dtype)
    q = x / d
    r = q - tl.floor(q / 2.0) * 2.0
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_rem_kernel[grid](x, out, self.denominator, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
