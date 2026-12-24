import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference semantics (reference.py):
#   x = torch.split(x, split_size, dim=input_size)      # chunked on axis
#   x = [torch.clamp(c, min, max) for c in x]           # clamp each chunk
#   x = torch.cat(x, dim=input_size)                    # concat back
#
# With the episode's init (input_size=3, split_size=100, shape (4,3,400,400))
# the split axis tiles evenly, so the per-chunk clamp + cat reassemble into a
# contiguous output whose element i equals clamp(x[i]).  We compute that exact
# contiguous output with one real Triton elementwise clamp kernel: a contiguous
# one-shot grid (each program handles one contiguous tile of a fresh output
# buffer), loading every input element and storing the clamped value.  No
# torch.split/clamp/cat is used; the operator runs entirely inside Triton.
# ---------------------------------------------------------------------------


@triton.jit
def _clamp_cat_kernel(x_ptr, y_ptr, n_elements, MINV, MAXV, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    clamped = tl.minimum(tl.maximum(vals, MINV), MAXV)
    tl.store(y_ptr + offs, clamped, mask=mask)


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
        y = torch.empty_like(x)
        numel = x.numel()
        if numel > 0:
            BLOCK_SIZE = 128
            _clamp_cat_kernel[(triton.cdiv(numel, BLOCK_SIZE),)](
                x, y, numel, self.min_value, self.max_value,
                BLOCK_SIZE=BLOCK_SIZE)
        return y
