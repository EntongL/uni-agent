import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_roll_kernel(x_ptr, out_ptr, rows, dim_len, repeat, shift, BLOCK: tl.constexpr):
    # out is [rows, dim_len*repeat]. out[row, col] = x[row, src_row] where
    # src_row = ((col - shift) mod (dim_len*repeat)) // repeat.
    # This performs repeat_interleave along the dim followed by roll(shift)
    # along the dim, entirely in the kernel. Only the output index (col) is
    # divided/moduloed; the source row is a clean integer in [0, dim_len), so
    # the wrap boundary at col=0 is exact.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = dim_len * repeat
    total = rows * width
    mask = idx < total
    row = idx // width
    col = idx % width
    src_row = ((col - shift) % width) // repeat
    val = tl.load(x_ptr + row * dim_len + src_row, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        # Keep plain Python ints so Triton scalar arguments are handled
        # consistently on the Ascend backend.
        if isinstance(repeats, (list, tuple)):
            repeats = int(repeats[0])
        if isinstance(shifts, (list, tuple)):
            shifts = int(shifts[0])
        if isinstance(dimensions, (list, tuple)):
            dimensions = int(dimensions[0])
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        r = int(self.repeats)
        s = int(self.shifts)
        d = int(self.dimensions)
        dim_len = x.shape[d]
        width = dim_len * r
        rows = x.numel() // dim_len
        out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(rows * width, 256),)
        _repeat_roll_kernel[grid](x, out, rows, dim_len, r, s, BLOCK=256)
        shape = list(x.shape)
        shape[d] = width
        return out.reshape(shape)
