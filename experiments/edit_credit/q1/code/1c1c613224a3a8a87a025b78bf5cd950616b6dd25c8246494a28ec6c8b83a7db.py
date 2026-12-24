import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr,
    N, repeats, dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # linear output index
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    idx = tl.minimum(idx, N - 1)
    # source index: floor(idx / repeats)
    src = idx // repeats
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


@triton.jit
def _roll_kernel(
    x_ptr, out_ptr,
    N, shift, dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    idx = tl.minimum(idx, N - 1)
    # out[idx] = x[(idx - shift) mod N]; shift passed in already normalized >= 0
    src = (idx - shift) % N
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + idx, val, mask=mask)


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
        # repeat_interleave along `dimensions`
        out_shape = list(shape)
        out_shape[dimensions] = shape[dimensions] * repeats
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK = 256
        grid = ((total + BLOCK - 1) // BLOCK,)
        _repeat_interleave_kernel[grid](
            x, out, total, repeats, dimensions, BLOCK=BLOCK,
        )
        # roll along `dimensions` by `shifts`
        # normalize shift to [0, dim_size) so the kernel never sees a negative
        # shift (avoids integer underflow); matches torch negative-index wrap.
        dim_size = out_shape[dimensions]
        norm_shift = shifts % dim_size if dim_size > 0 else 0
        rolled = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _roll_kernel[grid](
            out, rolled, total, norm_shift, dimensions, BLOCK=BLOCK,
        )
        return rolled
