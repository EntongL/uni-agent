import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    n_in, n_after,
    repeats,
    N_AFTER: tl.constexpr,
):
    # Each program handles one (o_idx, row) pair.
    o_idx = tl.program_id(0)
    row = tl.program_id(1)
    n_out_dim = n_in * repeats
    if o_idx < n_out_dim:
        i = o_idx // repeats
        a = tl.arange(0, N_AFTER)
        x_off = row * n_in * n_after + i * n_after + a
        out_off = row * n_out_dim * n_after + o_idx * n_after + a
        val = tl.load(x_ptr + x_off)
        tl.store(out_ptr + out_off, val)


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    n, n_after, shift,
    N_AFTER: tl.constexpr,
):
    # Each program handles one (j, row) pair.
    j = tl.program_id(0)
    row = tl.program_id(1)
    if j < n:
        src = (j - shift) % n
        if src < 0:
            src += n
        a = tl.arange(0, N_AFTER)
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
        n_rows = 1
        for d in range(dim):
            n_rows *= shape[d]

        out_shape = list(shape)
        out_shape[dim] = n_out_dim
        rep_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        _repeat_interleave_kernel[(n_out_dim, n_rows)](
            x, rep_out,
            n_in, n_after, repeats,
            N_AFTER=triton.next_power_of_2(max(1, n_after)),
        )

        roll_out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        _roll_kernel[(n_out_dim, n_rows)](
            rep_out, roll_out,
            n_out_dim, n_after, shift,
            N_AFTER=triton.next_power_of_2(max(1, n_after)),
        )

        return roll_out
