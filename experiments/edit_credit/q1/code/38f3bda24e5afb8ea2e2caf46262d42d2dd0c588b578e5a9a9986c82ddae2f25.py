import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elements
    # load complex64 as two float32 halves: real at 2*offs, imag at 2*offs+1
    # reinterpret via pointer arithmetic on the underlying float32 storage
    x_re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
    x_im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
    # exp of complex: e^(a+bi) = e^a * (cos b + i sin b)
    ea = tl.exp(x_re)
    out_re = ea * tl.cos(x_im)
    out_im = ea * tl.sin(x_im)
    # view_as_real: output is float32 with last dim doubled
    # out layout: [batch, height, width, 2] -> element (i, 2) = re, (i, 1) = im
    # flat index for out: offs * 2 + 0 = re, offs * 2 + 1 = im
    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x is complex64 [batch, height, width]
        # result is float32 [batch, height, width, 2]
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 1024
        grid = (256,)
        # pass x as a float32 view of its underlying storage
        x_flat = x.view(torch.float32).view(-1)
        out_flat = out.view(-1)
        _exp_view_as_real_kernel[grid](x_flat, out_flat, total, BLOCK=BLOCK)
        return out
