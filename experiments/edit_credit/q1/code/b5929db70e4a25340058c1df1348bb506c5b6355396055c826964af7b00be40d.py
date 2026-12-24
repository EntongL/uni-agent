import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    n_in, repeats,
    BLOCK: tl.constexpr,
):
    # Each program handles one output element index j in [0, n_in*repeats)
    j = tl.program_id(0)
    n_out = n_in * repeats
    if j < n_out:
        src = j // repeats
        val = tl.load(x_ptr + src)
        tl.store(out_ptr + j, val)


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    n, shift,
    BLOCK: tl.constexpr,
):
    # Each program handles one output element index j in [0, n)
    j = tl.program_id(0)
    if j < n:
        src = (j - shift) % n
        val = tl.load(x_ptr + src)
        tl.store(out_ptr + j, val)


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
        n_out = n_in * repeats

        # Flatten x
        x_flat = x.view(-1)

        # Step 1: repeat_interleave
        rep_flat = torch.empty(n_out, device=x.device, dtype=x.dtype)
        _repeat_interleave_kernel[(n_out,)](
            x_flat, rep_flat,
            n_in, repeats,
            BLOCK=triton.next_power_of_2(max(1, n_out)),
        )

        # Step 2: roll
        out_flat = torch.empty(n_out, device=x.device, dtype=x.dtype)
        _roll_kernel[(n_out,)](
            rep_flat, out_flat,
            n_out, shift,
            BLOCK=triton.next_power_of_2(max(1, n_out)),
        )

        # Reshape to match expected output shape
        out_shape = list(shape)
        out_shape[dim] = n_out
        return out_flat.view(out_shape)
