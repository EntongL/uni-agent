import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(real_ptr, imag_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < total_elements
    re = tl.load(real_ptr + offset, mask=mask, other=0.0)
    im = tl.load(imag_ptr + offset, mask=mask, other=0.0)
    exp_re = tl.exp(re)
    # exp(complex) = exp(re) * (cos(im) + i*sin(im))
    out_real = exp_re * tl.cos(im)
    out_imag = exp_re * tl.sin(im)
    # interleave real, imag into output (view_as_real layout)
    tl.store(out_ptr + 2 * offset, out_real, mask=mask)
    tl.store(out_ptr + 2 * offset + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        real = x.real
        imag = x.imag
        n = x.numel()
        out = torch.empty(2 * n, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _exp_view_as_real_kernel[grid](real, imag, out, n, BLOCK=BLOCK)
        return out
