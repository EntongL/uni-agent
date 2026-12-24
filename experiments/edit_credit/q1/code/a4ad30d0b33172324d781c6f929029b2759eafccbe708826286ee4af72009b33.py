import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr, out_ptr,
    n_out, r, shift,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    # source index in the repeated (length n_out) vector for this output slot
    src = offs - shift
    src = tl.where(src < 0, src + n_out, src)
    # map repeated index back to original input index
    orig = src // r
    vals = tl.load(x_ptr + orig, mask=mask, other=0)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        n_out = x.numel() * self.repeats
        BLOCK = 128
        out = torch.empty((n_out,), device=x.device, dtype=x.dtype)
        grid = ((n_out + BLOCK - 1) // BLOCK,)
        _repeat_interleave_roll_kernel[grid](
            x, out, n_out, self.repeats, self.shifts, BLOCK=BLOCK,
        )
        return out
