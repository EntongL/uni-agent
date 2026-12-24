import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    n_in, repeats,
    BLOCK: tl.constexpr,
):
    # Each program handles one input element index i.
    # Output positions: [i*repeats, i*repeats+1, ..., (i+1)*repeats-1]
    i = tl.program_id(0)
    if i < n_in:
        val = tl.load(x_ptr + i)
        offs = tl.arange(0, BLOCK)
        mask = offs < repeats
        tl.store(out_ptr + i * repeats + offs, val, mask=mask)


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    n, shift,
    BLOCK: tl.constexpr,
):
    # Each program handles one output index j.
    # out[j] = x[(j - shift) % n]
    j = tl.program_id(0)
    if j < n:
        src = (j - shift) % n
        val = tl.load(x_ptr + src)
        tl.store(out_ptr + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        # repeat_interleave along self.dimensions
        dim = self.dimensions
        n_in = x.size(dim)
        repeats = self.repeats
        shift = self.shifts

        # repeat_interleave output size along dim
        n_out = n_in * repeats

        rep_out = torch.empty_like(x)
        rep_out = torch.empty(
            list(x.shape[:dim]) + [n_out] + list(x.shape[dim + 1:]),
            device=x.device, dtype=x.dtype,
        )

        _repeat_interleave_kernel[(n_in,)](
            x, rep_out, n_in, repeats,
            BLOCK=triton.next_power_of_2(repeats),
        )

        # roll along dim
        roll_out = torch.empty_like(rep_out)
        _roll_kernel[(n_out,)](
            rep_out, roll_out, n_out, shift,
            BLOCK=triton.next_power_of_2(max(1, n_out)),
        )

        return roll_out
