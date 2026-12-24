import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, n, r, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK
    offs = i + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(X + offs, mask=mask)
    base = offs * r
    j = tl.arange(0, BLOCK)
    tile_mask = (base[:, None] + j[None, :] < n * r) & mask[:, None]
    tl.store(Out + base[:, None] + j[None, :], tl.broadcast_to(vals[:, None], (BLOCK, BLOCK)), mask=tile_mask)


@triton.jit
def _roll_kernel(In, Out, n, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = (offs - shift) % n
    vals = tl.load(In + src, mask=mask)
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

        BLOCK = 64
        if n_in > 0:
            grid1 = (triton.cdiv(n_in, BLOCK),)
            _repeat_interleave_kernel[grid1](x, out, n_in, r, BLOCK=BLOCK)
            grid2 = (triton.cdiv(out.numel(), BLOCK),)
            _roll_kernel[grid2](out, out, out.numel(), shift, BLOCK=BLOCK)
        return out
