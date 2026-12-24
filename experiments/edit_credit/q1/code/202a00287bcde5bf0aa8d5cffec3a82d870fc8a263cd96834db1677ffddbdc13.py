import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, rows, inner, dim_size, shift):
    # One program per output row r. r -> o = r // dim_size, d = r % dim_size.
    # Roll along dim axis: out[o,d,i] = x[o,(d-shift)%dim_size,i].
    # Scalar loop over the contiguous inner block; no masks, no arange.
    r = tl.program_id(0)
    d = r % dim_size
    o = r // dim_size
    src_d = (d - shift) % dim_size
    src_base = o * (dim_size * inner) + src_d * inner
    dst_base = o * (dim_size * inner) + d * inner
    for i in range(0, inner):
        v = tl.load(x_ptr + src_base + i)
        tl.store(out_ptr + dst_base + i, v * v)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        dim_size = shape[self.dim]
        inner = 1
        for s in shape[self.dim + 1:]:
            inner *= s
        rows = x.numel() // inner
        _roll_pow_kernel[(rows,)](
            x, out, rows, inner, dim_size, self.shift,
        )
        return out
