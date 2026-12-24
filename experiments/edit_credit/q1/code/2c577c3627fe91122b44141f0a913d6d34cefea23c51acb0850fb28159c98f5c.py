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
    # exp(complex) real part = exp(re) * cos(im)
    result = tl.exp(re) * tl.cos(im)
    tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        real = x.real
        imag = x.imag
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total_elements, BLOCK),)
        _exp_view_as_real_kernel[grid](real, imag, out, total_elements, BLOCK=BLOCK)
        return out
