import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(buf_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # buf_ptr: underlying float32 storage of complex64, interleaved [re,im,re,im,...]
    pid = tl.program_id(0)
    offset = pid * BLOCK
    mask = offset < total_elements
    base = 2 * offset
    re = tl.load(buf_ptr + base, mask=mask, other=0.0)
    im = tl.load(buf_ptr + base + 1, mask=mask, other=0.0)
    exp_re = tl.exp(re)
    out_real = exp_re * tl.cos(im)
    out_imag = exp_re * tl.sin(im)
    # interleave [re0,im0,re1,im1,...] via join -> [BLOCK,2] -> reshape [2*BLOCK]
    row = tl.arange(0, 2 * BLOCK)
    real_bcast = tl.reshape(tl.join(out_real, out_imag), (2 * BLOCK,))
    tl.store(out_ptr + base + row, real_bcast, mask=row < 2 * total_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        buf = x.contiguous().view(torch.float32)
        out = torch.empty(2 * n, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _exp_view_as_real_kernel[grid](buf, out, n, BLOCK=BLOCK)
        return out
