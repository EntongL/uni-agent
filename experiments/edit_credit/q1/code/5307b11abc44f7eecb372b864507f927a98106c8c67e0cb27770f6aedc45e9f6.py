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
    #
    # After repeat_interleave along the (flattened) dimension the sequence has
    # length period = N_IN * R, where input element i occupies output offsets
    # [i*R, (i+1)*R).  torch.roll(x, shifts=SHIFT) is a right circular shift,
    # so output offset o is filled by the repeated element at index
    #     src = (o - SHIFT) mod period.
    # SHIFT is pre-normalised to [0, period), so (period - SHIFT) is in
    # [0, period) and (o + period - SHIFT) is in [0, 2*period): always
    # non-negative, so the single % is an exact positive modulo (safe on
    # hardware where signed integer % of a negative dividend is undefined).
    # The source input element is src // R.
    period = N_IN * R
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N_OUT, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N_OUT
        src = (offs + (period - SHIFT)) % period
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
        # x is a single torch.Tensor; return a single torch.Tensor.
        x = x.contiguous()
        r = int(self.repeats)
        dim = int(self.dimensions)

        shape = list(x.shape)
        n_in = x.numel()
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        n_out = out.numel()
        if n_out > 0:
            period = n_in * r
            shift = int(self.shifts) % period if period != 0 else 0
            BLOCK = 64
            grid = (256,)
            _repeat_interleave_roll_kernel[grid](
                x, out,
                n_out, r, shift, n_in,
                BLOCK=BLOCK,
            )
        return out
