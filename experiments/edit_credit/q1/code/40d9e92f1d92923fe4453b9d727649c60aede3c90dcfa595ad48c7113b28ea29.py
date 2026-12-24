import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(
    x_ptr,
    out_ptr,
    N, H, W,
    shift0, shift1,
    ROWS_PER_PROG,
):
    pid = tl.program_id(0)

    # row-major index of first row handled by this program
    r0 = pid * ROWS_PER_PROG
    rN = tl.minimum(r0 + ROWS_PER_PROG, N * H)

    for r in range(r0, rN):
        b = r // H
        h = r % H

        sb = (b - shift0) % N
        sh = (h + shift1) % H

        src_base = x_ptr + (sb * H + sh) * W
        dst_base = out_ptr + (b * H + h) * W

        for w0 in tl.static_range(0, W, 256):
            offs = w0 + tl.arange(0, 256)
            val = tl.load(src_base + offs)
            tl.store(dst_base + offs, val)


def _launch(x, shift0, shift1, out):
    N, H, W = x.shape
    ROWS_PER_PROG = 128
    grid = (triton.cdiv(N * H, ROWS_PER_PROG),)
    _roll2d_kernel[grid](x, out, N, H, W, shift0, shift1, ROWS_PER_PROG)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        out = torch.empty_like(x)
        shift0, shift1 = self.shift
        _launch(x, shift0, shift1, out)
        return out


batch_size = 16
height = 128
width = 256
shift = (1, -2)


def get_inputs():
    x = torch.randn(batch_size, height, width)
    return [x]


def get_init_inputs():
    return [shift]
