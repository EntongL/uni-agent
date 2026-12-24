import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr, out_ptr,
    N, repeats, shift,
    BLOCK: tl.constexpr,
):
    # Fused repeat_interleave + roll along the (last) dimension.
    #   repeated[r] = x[r // repeats]          (r in [0, N))
    #   out[r]      = repeated[(r - shift) % N]
    # so   out[r] = x[((r - shift) % N) // repeats]
    # N = total output size along the rolled dim = M * repeats.
    # Grid is (N // BLOCK,) so each program handles exactly one tile of BLOCK.
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    src_repeated = (idx - shift) % N
    src_x = src_repeated // repeats
    val = tl.load(x_ptr + src_x)
    tl.store(out_ptr + idx, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        repeats = self.repeats
        shifts = self.shifts
        dimensions = self.dimensions
        x = x.contiguous()
        shape = list(x.shape)
        out_shape = list(shape)
        out_shape[dimensions] = shape[dimensions] * repeats
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # Total number of elements along the rolled (last) dimension.
        N = shape[dimensions] * repeats
        # Normalize shift to [0, N) so the kernel never sees a negative shift
        # (matches torch.roll negative-index wrap-around semantics).
        norm_shift = shifts % N if N > 0 else 0
        # BLOCK divides N (N = M * repeats, BLOCK divides repeats) so the grid
        # is exact and no masked/partial tile is needed.
        BLOCK = repeats if repeats >= 1 else 1
        grid = (N // BLOCK,)
        _repeat_interleave_roll_kernel[grid](
            x, out, N, repeats, norm_shift, BLOCK=BLOCK,
        )
        return out
