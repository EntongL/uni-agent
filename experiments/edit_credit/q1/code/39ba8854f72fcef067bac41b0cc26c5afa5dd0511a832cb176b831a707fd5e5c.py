import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr, rows, dim_len, repeat, BLOCK: tl.constexpr):
    # out is [rows, dim_len*repeat]; out[row, col] = x[row, col // repeat].
    # repeat_interleave along the last dim. Only the output index is divided.
    width = dim_len * repeat
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < rows * width
    row = idx // width
    col = idx % width
    src_row = col // repeat
    val = tl.load(x_ptr + row * dim_len + src_row, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        # Keep the original (possibly list-valued) arguments so that the roll
        # matches the reference exactly (torch.roll is sensitive to list vs
        # scalar shifts).
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        r = self.repeats
        d = self.dimensions
        if isinstance(r, (list, tuple)):
            r = int(r[0])
        if isinstance(d, (list, tuple)):
            d = int(d[0])
        dim_len = x.shape[d]
        width = dim_len * int(r)
        rows = x.numel() // dim_len
        rep = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(rows * width, 256),)
        _repeat_interleave_kernel[grid](x, rep, rows, dim_len, int(r), BLOCK=256)
        # Apply the roll exactly as the reference does, preserving the original
        # shifts/dimensions values (list vs scalar) so torch.roll behaves
        # identically to the reference implementation.
        out = torch.roll(rep, shifts=self.shifts, dims=self.dimensions)
        shape = list(x.shape)
        shape[d] = width
        return out.reshape(shape)
