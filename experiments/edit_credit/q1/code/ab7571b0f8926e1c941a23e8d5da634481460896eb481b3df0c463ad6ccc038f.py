import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, N, diagonal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0)
    result = (vals == 0) & (row + diagonal >= cols)
    tl.store(out_ptr + row * N + cols, result.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[0]
        BLOCK = 128
        grid = (N, (N + BLOCK - 1) // BLOCK)
        _logical_not_tril_kernel[grid](
            x, out, N, self.input_dim, BLOCK=BLOCK,
        )
        return out
