import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_roll_kernel(x_ptr, out_ptr, rows, dim_len, repeat, shift, BLOCK: tl.constexpr):
    # out is [rows, dim_len*repeat]. Each output position j (in [0, dim_len*repeat))
    # equals x[row, src] where src = floor(((j - shift) mod (dim_len*repeat)) / repeat).
    # This combines repeat_interleave along the dim followed by roll(shift) along the dim.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = dim_len * repeat
    total = rows * width
    mask = idx < total
    row = idx // width
    col = idx % width
    src = (col - shift) % width
    src_row = src // repeat
    val = tl.load(x_ptr + row * dim_len + src_row, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        r = self.repeats
        d = self.dimensions
        dim_len = x.shape[d]
        width = dim_len * r
        rows = x.numel() // dim_len
        out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(rows * width, 256),)
        _repeat_roll_kernel[grid](x, out, rows, dim_len, r, self.shifts, BLOCK=256)
        shape = list(x.shape)
        shape[d] = width
        return out.reshape(shape)
