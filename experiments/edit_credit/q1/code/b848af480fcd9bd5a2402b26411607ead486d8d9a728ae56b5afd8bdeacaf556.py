import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# view_as_real(exp(x)) for a complex64 input x of shape (B, H, W).
#
# exp of a complex z = re + i*im is:
#     real(z) = exp(re) * cos(im)
#     imag(z) = exp(re) * sin(im)
# view_as_real then interleaves into a float32 tensor of shape (B, H, W, 2)
# where out[..., 0] = real, out[..., 1] = imag.
#
# Complex64 is stored contiguously as [re0, im0, re1, im1, ...] in memory.
# Re-reading that buffer as a float32 view gives element 2k = re_k and
# element 2k + 1 = im_k, so we load the two float32 values per element.
#
# A fixed grid of 256 programs loops over tiles with tl.num_programs(0); a
# small per-tile vector keeps the CANN/Ascend on-chip buffer (UB) well within
# the device limit.
# ---------------------------------------------------------------------------
@triton.jit
def _exp_view_as_real_kernel(
    x_ptr,          # float32 view of the complex64 buffer (2 float32 per element)
    out_ptr,        # float32 output, shape (B, H, W, 2)
    N,              # number of complex elements
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * TILE, N, num * TILE):
        offs = start + tl.arange(0, TILE)
        mask = offs < N

        re = tl.load(x_ptr + 2 * offs, mask=mask)
        im = tl.load(x_ptr + 2 * offs + 1, mask=mask)

        e = tl.exp(re)
        real_out = e * tl.cos(im)
        imag_out = e * tl.sin(im)

        obase = offs * 2
        tl.store(out_ptr + obase, real_out, mask=mask)
        tl.store(out_ptr + obase + 1, imag_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(
            x.shape + (2,), dtype=torch.float32, device=x.device
        )
        # float32 view of the complex64 buffer (2 float32 per complex element)
        x_view = x.view(torch.float32)
        TILE = 256
        grid = (256,)
        _exp_view_as_real_kernel[grid](x_view, out, N, TILE=TILE)
        return out
