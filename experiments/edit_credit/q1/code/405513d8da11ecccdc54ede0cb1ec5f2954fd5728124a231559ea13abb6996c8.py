import torch
import triton
import triton.language as tl


@triton.jit
def _roll_tril_kernel(x_ptr, out_ptr, M, N, shift, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # output[row, col] = x[row, (col - shift) mod N] if row >= col else 0
    src_col = (col - shift + N) % N
    val = tl.load(x_ptr + row * N + src_col)
    result = tl.where(row >= col, val, 0.0)
    tl.store(out_ptr + row * N + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim, input_shape):
        super().__init__()
        self.shift = shift
        self.dim = dim
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        grid = (M, N)
        _roll_tril_kernel[grid](x, out, M, N, self.shift, self.dim, BLOCK=1)
        return out
