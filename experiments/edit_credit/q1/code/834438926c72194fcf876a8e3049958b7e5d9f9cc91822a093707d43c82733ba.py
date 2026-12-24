import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    n, r,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # each source index i maps to output positions [i*r, (i+1)*r)
    src = offs // r
    src_vals = tl.load(x_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + offs, src_vals, mask=mask)


@triton.jit
def _roll_kernel(
    in_ptr, out_ptr,
    n, shift,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = (offs - shift) % n
    vals = tl.load(in_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 128
        rep = torch.empty_like(x)
        grid1 = ((n + BLOCK - 1) // BLOCK,)
        _repeat_interleave_kernel[grid1](
            x, rep, n, self.repeats, BLOCK=BLOCK,
        )
        out = torch.empty_like(rep)
        grid2 = ((n + BLOCK - 1) // BLOCK,)
        _roll_kernel[grid2](
            rep, out, n, self.shifts, BLOCK=BLOCK,
        )
        return out
