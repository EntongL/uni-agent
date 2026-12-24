import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    dim, n_in, n_after,
    repeats,
):
    # Each program handles one output index along dim (o_idx in [0, n_in*repeats)).
    # row-major: offset = o_before * n_in * n_after + o_idx * n_after + o_after
    o_idx = tl.program_id(0)
    n_out_dim = n_in * repeats
    if o_idx < n_out_dim:
        i = o_idx // repeats
        o_before = tl.program_id(1)
        # x offset: o_before * n_in * n_after + i * n_after
        x_off = o_before * n_in * n_after + i * n_after
        out_off = o_before * n_out_dim * n_after + o_idx * n_after
        for a in range(0, n_after):
            val = tl.load(x_ptr + x_off + a)
            tl.store(out_ptr + out_off + a, val)


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    dim, n, n_after, shift,
):
    # Each program handles one output index along dim (j in [0, n)).
    # out[j] = x[(j - shift) % n]
    j = tl.program_id(0)
    if j < n:
        src = (j - shift) % n
        if src < 0:
            src += n
        row = tl.program_id(1)
        for a in range(0, n_after):
            val = tl.load(x_ptr + row * n * n_after + src * n_after + a)
            tl.store(out_ptr + row * n * n_after + j * n_after + a, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        dim = self.dimensions
        repeats = self.repeats
        shift = self.shifts

        if isinstance(repeats, (list, tuple)):
            repeats = repeats[dim]
        if isinstance(shift, (list, tuple)):
            shift = shift[dim]
        if isinstance(dim, (list, tuple)):
            dim = dim[0]

        x = x.contiguous()
        shape = list(x.shape)
        n_in = shape[dim]
        n_after = 1
        for d in range(dim + 1, len(shape)):
            n_after *= shape[d]

        n_out_dim = n_in * repeats

        # Build repeat_interleave output shape
        out_shape = list(shape)
        out_shape[dim] = n_out_dim
        rep_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        n_rows = 1
        for d in range(dim):
            n_rows *= shape[d]

        _repeat_interleave_kernel[(n_out_dim, n_rows)](
            x, rep_out,
            dim, n_in, n_after,
            repeats,
        )

        roll_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        _roll_kernel[(n_out_dim, n_rows)](
            rep_out, roll_out,
            dim, n_out_dim, n_after, shift,
        )

        return roll_out
