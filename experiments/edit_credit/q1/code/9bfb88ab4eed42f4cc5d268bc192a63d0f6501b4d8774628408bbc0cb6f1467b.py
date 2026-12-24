import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_addcmul_kernel(X, Y, Z, Out,
                            batch_size, dimension,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    batch = pid // (dimension * dimension)
    rem = pid % (dimension * dimension)
    row = rem // dimension
    col = rem % dimension

    x_base = X + batch * dimension * dimension
    y_base = Y + batch * dimension * dimension
    z_base = Z + batch * dimension * dimension

    offs = tl.arange(0, BLOCK)
    mask = offs < dimension

    x_row = tl.load(x_base + row * dimension + offs, mask=mask, other=0.0)
    y_col = tl.load(y_base + offs * dimension + col, mask=mask, other=0.0)
    acc = tl.sum(x_row * y_col)

    z_val = tl.load(z_base + row * dimension + col)
    y_val = tl.load(y_base + row * dimension + col)
    result = acc + z_val * y_val

    out_base = Out + batch * dimension * dimension
    tl.store(out_base + row * dimension + col, result)


def _launch(x, y, z, out, batch_size, dimension):
    BLOCK = 16
    grid = (batch_size * dimension * dimension,)
    _matmul_addcmul_kernel[grid](
        x, y, z, out,
        batch_size, dimension,
        BLOCK=BLOCK,
    )


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        dimension = self.dimension
        _launch(x, y, z, out, batch_size, dimension)
        return out
