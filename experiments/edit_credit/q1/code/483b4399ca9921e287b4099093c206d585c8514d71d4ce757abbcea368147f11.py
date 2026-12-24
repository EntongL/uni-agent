import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr, shift, dim_size, inner_size, n_elements,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # dim_pos = (offs // inner_size) % dim_size
    dim_pos = (offs // inner_size) % dim_size
    # torch.roll: out[..., i, ...] = x[..., (i - shift) % dim_size, ...]
    # add dim_size to keep the modulo non-negative (Triton % truncates toward zero)
    src_dim_pos = (dim_pos - shift + dim_size) % dim_size
    outer_part = offs // (dim_size * inner_size)
    inner_offset = offs % inner_size
    src_idx = outer_part * dim_size * inner_size + src_dim_pos * inner_size + inner_offset
    x = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    y = x * x
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        dim = self.dim % ndim
        dim_size = shape[dim]
        inner_size = torch.prod(torch.tensor(shape[dim + 1:], dtype=torch.int64)).item() if dim + 1 < ndim else 1
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _roll_pow_kernel[grid](
            x, out, self.shift, dim_size, inner_size, n_elements,
            BLOCK=BLOCK,
        )
        return out
