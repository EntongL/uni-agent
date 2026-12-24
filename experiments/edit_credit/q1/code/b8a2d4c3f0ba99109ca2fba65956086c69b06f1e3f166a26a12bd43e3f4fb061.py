import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                     batch, in_ch, pad1, pad2, plane,
                     divisor, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    plane_elems = plane
    off = tl.arange(0, BLOCK)
    mask = off < plane_elems
    if c < in_ch:
        vals = tl.load(x_ptr + b * in_ch * plane + c * plane + off,
                       mask=mask, other=0.0)
        vals = vals / divisor
    elif c < in_ch + pad1:
        idx = c - in_ch
        vals = tl.load(t1_ptr + idx * plane + off, mask=mask, other=0.0)
    else:
        idx = c - in_ch - pad1
        vals = tl.load(t2_ptr + idx * plane + off, mask=mask, other=0.0)
    tl.store(out_ptr + b * (in_ch + pad1 + pad2) * plane + c * plane + off,
             vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch = x.shape[0]
        in_ch = x.shape[1]
        plane = x.shape[2] * x.shape[3]
        pad1 = self.channels - in_ch
        pad2 = self.channels - in_ch
        total_ch = in_ch + pad1 + pad2
        out = torch.empty((batch, total_ch, x.shape[2], x.shape[3]),
                          device=x.device, dtype=x.dtype)
        grid = (batch, total_ch)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            batch, in_ch, pad1, pad2, plane,
            self.divisor,
            BLOCK=1024,
        )
        return out
