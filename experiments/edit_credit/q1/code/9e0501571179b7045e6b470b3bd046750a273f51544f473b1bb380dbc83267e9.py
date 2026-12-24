import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # x_ptr is a float32 view over the complex64 buffer (complex64 is two
    # float32 channels in memory). offs indexes the flattened complex elements.
    re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)

    # e^z = e^re * (cos(im) + i * sin(im))
    er = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)

    out_re = er * c
    out_im = er * s

    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty(
            x.shape[0], x.shape[1], x.shape[2], 2,
            dtype=torch.float32, device=x.device,
        )
        # Reinterpret the complex64 buffer as float32 so Triton's binder sees a
        # supported pointer dtype; each complex element is two float32 values.
        xf = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xf, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
