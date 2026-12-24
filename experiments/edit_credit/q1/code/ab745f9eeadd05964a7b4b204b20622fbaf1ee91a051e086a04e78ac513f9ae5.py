import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    X, Out,
    N_OUT, R, SHIFT, N_IN,
    BLOCK: tl.constexpr,
):
    # Fused repeat_interleave(x, R, dim) followed by roll(SHIFT, dim).
    # The output is the length-(N_IN*R) repeated sequence rolled right by
    # SHIFT.  For output offset o the source input element is:
    #     src = ((o - SHIFT) mod (N_IN * R)) // R
    # with SHIFT normalized to [0, N_IN*R), so (o - SHIFT) is always
    # non-negative (o >= 0).  Only positive modulo and one positive
    # integer division are used.
    period = N_IN * R
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N_OUT, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N_OUT
        src = (offs - SHIFT) % period
        src_linear = src // R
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
        dim = int(self.dimensions)

        shape = list(x.shape)
        n_in = x.numel()
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if n_in > 0:
            BLOCK = 64
            n_out = out.numel()
            period = n_in * r
            shift = (int(self.shifts) % period) if period != 0 else 0
            grid = (256,)
            _repeat_interleave_roll_kernel[grid](
                x, out,
                n_out, r, shift, n_in,
                BLOCK=BLOCK,
            )
        return out
