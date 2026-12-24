import torch
import triton
import triton.language as tl


@triton.jit
def _fused_repeat_interleave_roll_kernel(
    x_ptr, out_ptr,
    n_in, n_out, repeats, shift,
    BLOCK: tl.constexpr,
):
    # Each output position j in [0, n_out) gets x_flat[(j - shift) % n_out // repeats]
    # We process BLOCK output elements per program iteration.
    total = n_out
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    for start in range(pid * BLOCK, total, num_prog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # Source index in the rolled, repeated array
        src_rolled = (offs - shift) % n_out
        # Map back to original x index via repeat_interleave
        src_x = src_rolled // repeats
        val = tl.load(x_ptr + src_x, mask=mask, other=0.0)
        tl.store(out_ptr + offs, val, mask=mask)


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

        out_shape = list(shape)
        out_shape[dim] = n_out
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        # Flatten x to 1D for the kernel
        x_flat = x.view(-1)
        out_flat = out.view(-1)

        _fused_repeat_interleave_roll_kernel[(256,)](
            x_flat, out_flat,
            n_in, n_out, repeats, shift,
            BLOCK=256,
        )

        return out
