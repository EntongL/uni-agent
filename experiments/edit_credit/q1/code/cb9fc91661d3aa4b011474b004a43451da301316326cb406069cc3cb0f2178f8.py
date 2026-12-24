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
    o_idx = tl.program_id(0)
    row = tl.program_id(1)
    n_out_dim = n_in * repeats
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
    j = tl.program_id(0)
    row = tl.program_id(1)
    src = (j - shift) % n
    a = tl.arange(0, N_AFTER)
    val = tl.load(x_ptr + row * n * n_after + src * n_after + a)
    tl.store(out_ptr + row * n * n_after + j * n_after + a, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        if isinstance(repeats, torch.Tensor):
            repeats = repeats.item()
        if isinstance(shifts, torch.Tensor):
            shifts = shifts.item()
        if isinstance(dimensions, torch.Tensor):
            dimensions = dimensions.item()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        dim = self.dimensions
        repeats = self.repeats
        shift = self.shifts

        # Ensure all are Python scalars
        if isinstance(repeats, (list, tuple)):
            repeats = int(repeats[dim])
        if isinstance(shift, (list, tuple)):
            shift = int(shift[dim])
        if isinstance(dim, (list, tuple)):
            dim = int(dim[0])
        else:
            dim = int(dim)
        repeats = int(repeats)
        shift = int(shift)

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
