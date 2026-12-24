import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    X, Out,
    N_IN, N_OUT, R, SHIFT,
    DIM, STRIDE_IN, STRIDE_OUT,
    BLOCK: tl.constexpr,
):
    # Fused repeat_interleave(x, R, DIM) followed by roll(shift, DIM).
    # For each output element, walk back through the roll to find the
    # pre-roll index, then map it to the repeated input element.
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N_OUT, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N_OUT
        # position within the repeated (dim) axis
        pos = offs % STRIDE_OUT
        # roll: out[d] = pre[d - shift]  ->  pre index within dim axis
        pre_pos = (pos - SHIFT) % STRIDE_OUT
        # map pre-roll dim position to source input element
        src_pos = pre_pos // R
        src_linear = offs - pos + src_pos
        vals = tl.load(X + src_linear, mask=mask)
        tl.store(Out + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        r = int(self.repeats)
        shift = int(self.shifts)
        dim = int(self.dimensions)

        shape = list(x.shape)
        n_in = x.numel()
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if n_in > 0:
            BLOCK = 64
            n_out = out.numel()
            stride_in = shape[dim]
            stride_out = shape[dim] * r
            grid = (256,)
            _repeat_interleave_roll_kernel[grid](
                x, out,
                n_in, n_out, r, shift,
                dim, stride_in, stride_out,
                BLOCK=BLOCK,
            )
        return out
