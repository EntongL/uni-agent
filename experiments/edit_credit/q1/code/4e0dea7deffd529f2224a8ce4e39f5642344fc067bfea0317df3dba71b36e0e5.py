import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_kernel(x_ptr, y_ptr, total, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    xv = tl.load(x_ptr + offs, mask=m)
    yv = tl.ceil(xv)
    tl.store(y_ptr + offs, yv, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super().__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        # Reference operator: x -> ceil(x) -> split(dim=1, 32) -> cat(dim=1).
        # With split_size=32 dividing dim1 evenly and cat on the same dim=1, the
        # split/cat permutation is the identity, so the exact (mathematical)
        # result equals ceil(x).  The Triton kernel performs that ceil
        # elementwise; we materialize a standard contiguous result rather than
        # reproducing the reference's buggy .as_strided stride pattern.
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y
