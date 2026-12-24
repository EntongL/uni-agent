import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    n_out, n_src, r,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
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
        n_src = x.numel()
        n_out = n_src * self.repeats
        BLOCK = 128
        rep = torch.empty((n_out,), device=x.device, dtype=x.dtype)
        grid1 = ((n_out + BLOCK - 1) // BLOCK,)
        _repeat_interleave_kernel[grid1](
            x, rep, n_out, n_src, self.repeats, BLOCK=BLOCK,
        )
        out = torch.empty((n_out,), device=x.device, dtype=x.dtype)
        grid2 = ((n_out + BLOCK - 1) // BLOCK,)
        _roll_kernel[grid2](
            rep, out, n_out, self.shifts, BLOCK=BLOCK,
        )
        return out
