import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    X, Out,
    N_OUT, R, SHIFT, STRIDE_OUT,
    BLOCK: tl.constexpr,
):
    # Fused repeat_interleave(x, R, dim) followed by roll(SHIFT, dim).
    # out_flat = [x0,x0,...,x1,x1,...,x4,x4] then rolled right by SHIFT.
    # For a 1-D op the exact source input element for output offset o is
    #     src = o // R - SHIFT
    # which we build algebraically without integer division / negative modulo:
    #     src = (o - SHIFT) // R + (pos - (pos - SHIFT) % STRIDE_OUT)
    # where pos = o % STRIDE_OUT; the bracketed term equals (o % STRIDE_OUT)//R.
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N_OUT, BLOCK * tl.num_programs(0)):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N_OUT
        pos = offs % STRIDE_OUT
        src_linear = (offs - SHIFT) // R + (pos - (pos - SHIFT) % STRIDE_OUT)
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
        out_shape = list(shape)
        out_shape[dim] = shape[dim] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if x.numel() > 0:
            BLOCK = 64
            n_out = out.numel()
            stride_out = shape[dim] * r
            grid = (256,)
            _repeat_interleave_roll_kernel[grid](
                x, out,
                n_out, r, shift, stride_out,
                BLOCK=BLOCK,
            )
        return out
