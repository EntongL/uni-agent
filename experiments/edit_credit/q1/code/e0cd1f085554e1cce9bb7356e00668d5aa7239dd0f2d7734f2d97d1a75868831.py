import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_gather_kernel(
    x_ptr,
    out_ptr,
    R, C,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (R * C)
    # meshgrid(arange(R), arange(C), indexing="ij")
    # coords[0][i,j] = i = row index, coords[1][i,j] = j = col index
    # x[coords[0], coords[1]][i,j] = x[i, j]
    # linear index into x (row-major, shape (R,C)) is i*C + j == offs
    val = tl.load(x_ptr + offs, mask=mask)
    val = tl.exp(val) - 1.0
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        R = self.input_shape[0]
        C = self.input_shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        total = R * C
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _expm1_gather_kernel[grid](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
