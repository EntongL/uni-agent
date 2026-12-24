import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, n_elements, shift, dim, dim_size,
                     inner, BLOCK: tl.constexpr):
    # x shape [outer, dim_size, inner]; out[o,d,i] = x[o,(d-shift)%dim_size,i]^2
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    i = offs % inner
    tmp = offs // inner
    d = tmp % dim_size
    src_d = (d - shift) % dim_size
    src_off = offs + (src_d - d) * inner
    x = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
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
            x, out, n_elements, self.shift, self.dim, dim_size,
            inner, BLOCK=BLOCK,
        )
        return out
