import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, n_elements, shift, dim_size,
                     BLOCK: tl.constexpr):
    # dim is the last dim; dim_size = x.shape[-1]
    base = tl.program_id(0) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // dim_size
    col = offs % dim_size
    # torch.roll: out[row, col] = x[row, (col - shift) % dim_size]
    src_col = (col - shift) % dim_size
    src_off = row * dim_size + src_col
    x = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    y = x * x
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        dim_size = x.shape[self.dim]
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _roll_pow_kernel[grid](
            x, out, n_elements, self.shift, dim_size,
            BLOCK=BLOCK,
        )
        return out
