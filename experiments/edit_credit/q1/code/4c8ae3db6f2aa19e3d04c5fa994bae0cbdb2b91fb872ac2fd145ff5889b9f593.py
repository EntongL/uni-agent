import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(re_ptr, im_ptr, out_ptr, numel):
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    mask = offs < numel
    re = tl.load(re_ptr + offs, mask=mask, other=0.0)
    im = tl.load(im_ptr + offs, mask=mask, other=0.0)
    # complex exp: e^re * (cos(im) + i*sin(im))
    ere = tl.exp(re)
    out_re = ere * tl.cos(im)
    out_im = ere * tl.sin(im)
    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        grid = (256,)
        _exp_view_as_real_kernel[grid](x.real, x.imag, out, numel)
        return out
