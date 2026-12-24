import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr, out_ptr,
    N, M, repeats, shift, dim,
    BLOCK: tl.constexpr,
):
    # N = total size of the repeated tensor (M * repeats)
    # M = size of x along the dim
    # out[o] = x[ ((o - shift) mod N) // repeats ]
    for off in tl.range(0, N, BLOCK):
        o = off + tl.arange(0, BLOCK)
        mask = o < N
        o_safe = tl.minimum(o, N - 1)
        src_repeated = (o_safe - shift) % N
        src_x = src_repeated // repeats
        val = tl.load(x_ptr + src_x, mask=mask)
        tl.store(out_ptr + o, val, mask=mask)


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
        N = out.numel()
        M = x.numel()
        # normalize shift to [0, N) to match torch negative-index wrap
        norm_shift = shifts % N if N > 0 else 0
        BLOCK = 256
        grid = (256,)
        _repeat_interleave_roll_kernel[grid](
            x, out, N, M, repeats, norm_shift, dimensions, BLOCK=BLOCK,
        )
        return out
