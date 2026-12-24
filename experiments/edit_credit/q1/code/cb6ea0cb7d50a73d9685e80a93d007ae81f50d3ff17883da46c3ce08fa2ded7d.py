import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr, n0, n1, n2, shift1, shift2):
    # x shape: (n0, n1, n2); roll shifts (shift1, shift2) on dims (1, 2)
    pid = tl.program_id(0)
    # flatten over dim0 and dim1; inner dim2 handled by tile
    TILE = 256
    # total elements in dim2 is n2 (256)
    # index over (n0 * n1) outer positions
    outer = pid
    i0 = outer // n1
    i1 = outer % n1
    # source indices after roll: out[i0, i1, i2] = sin(x[i0, (i1-shift1)%n1, (i2-shift2)%n2])
    src_i1 = (i1 - shift1) % n1
    offs = tl.arange(0, TILE)
    src_i2 = (offs - shift2) % n2
    src = tl.load(x_ptr + (i0 * n1 + src_i1) * n2 + src_i2)
    tl.store(out_ptr + (i0 * n1 + i1) * n2 + offs, tl.sin(src))


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        out = torch.empty_like(x)
        n0, n1, n2 = x.shape
        shift1, shift2 = self.shift_amount
        grid = (n0 * n1,)
        _roll_sin_kernel[grid](x, out, n0, n1, n2, shift1, shift2)
        return out
