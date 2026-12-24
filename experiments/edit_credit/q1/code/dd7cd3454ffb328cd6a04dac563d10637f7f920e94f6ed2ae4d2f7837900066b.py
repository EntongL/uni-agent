import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr,
    out_ptr,
    dim_size,
    shift,
    BLOCK: tl.constexpr,
):
    # x is contiguous with a single rolled axis of length dim_size.
    # out[i] = x[(i - shift) mod dim_size] ** 2
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    src = (offs - shift) % dim_size
    val = tl.load(x_ptr + src)
    tl.store(out_ptr + offs, val * val)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        dim_size = x.shape[self.dim]
        shift = self.shift % dim_size if dim_size > 0 else 0
        BLOCK = 128
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _roll_pow_kernel[grid](
            x,
            out,
            dim_size,
            shift,
            BLOCK=BLOCK,
        )
        return out
