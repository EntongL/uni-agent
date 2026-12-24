import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, n_elements, dim_size, inner, shift,
                     BLOCK: tl.constexpr):
    # x is a contiguous dense tensor of shape [outer, dim_size, inner].
    # Roll along the dim axis: out[o,d,i] = x[o,(d-shift)%dim_size,i] ** 2.
    # Flat element e -> o = e // (dim_size*inner); d = (e // inner) % dim_size;
    # i = e % inner. Source index differs only in the dim coordinate.
    base = tl.program_id(0) * BLOCK
    e = base + tl.arange(0, BLOCK)
    mask = e < n_elements
    i = e % inner
    tmp = e // inner
    d = tmp % dim_size
    src_d = (d - shift) % dim_size
    src_e = e + (src_d - d) * inner
    x = tl.load(x_ptr + src_e, mask=mask, other=0.0)
    tl.store(out_ptr + e, x * x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        # Materialize a dense contiguous tensor so every source element
        # (including the wrapped roll positions) is present in the buffer.
        x = x.clone().contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        dim_size = shape[self.dim]
        inner = 1
        for s in shape[self.dim + 1:]:
            inner *= s
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _roll_pow_kernel[grid](
            x, out, n_elements, dim_size, inner, self.shift,
            BLOCK=BLOCK,
        )
        return out
