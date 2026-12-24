import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, rows, inner, dim_size, shift,
                     BLOCK: tl.constexpr):
    # One program per output row r. r -> o = r // dim_size, d = r % dim_size.
    # Roll is along the dim axis: out[o,d,i] = x[o,(d-shift)%dim_size,i].
    # The inner block is contiguous, so just shift the base pointer.
    r = tl.program_id(0)
    d = r % dim_size
    o = r // dim_size
    src_d = (d - shift) % dim_size
    src_base = o * (dim_size * inner) + src_d * inner
    dst_base = o * (dim_size * inner) + d * inner
    i = tl.arange(0, BLOCK)
    mask = i < inner
    x = tl.load(x_ptr + src_base + i, mask=mask, other=0.0)
    tl.store(out_ptr + dst_base + i, x * x, mask=mask)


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
        BLOCK = max(16, triton.next_power_of_2(inner))
        _roll_pow_kernel[(rows,)](
            x, out, rows, inner, dim_size, self.shift,
            BLOCK=BLOCK,
        )
        return out
