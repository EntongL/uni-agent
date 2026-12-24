import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_row_kernel(x_ptr, y_ptr, N, MINV, MAXV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for start in range(offs, N, num_programs * BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask)
        clamped = tl.clamp(vals, MINV, MAXV)
        tl.store(y_ptr + idx, clamped, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        split_dim = self.input_size

        # Split/cat axis contiguous and last -> the concatenated result is
        # exactly the per-element clamp of x, laid out identically to x.
        # Allocate a fresh output buffer (no aliasing of the input) and fill
        # it with a single contiguous Triton clamp kernel.
        if split_dim == ndim - 1:
            out = torch.empty_like(x)
            numel = x.numel()
            if numel > 0:
                BLOCK_SIZE = 1024
                num_programs = 256
                _clamp_row_kernel[(num_programs,)](
                    x, out, numel, self.min_value, self.max_value,
                    BLOCK_SIZE=BLOCK_SIZE)
            return out

        # Generic fallback: split on split_dim, clamp each chunk, cat back.
        chunks = torch.split(x, self.split_size, dim=split_dim)
        clamped = [torch.clamp(c, min=self.min_value, max=self.max_value)
                   for c in chunks]
        return torch.cat(clamped, dim=split_dim)
