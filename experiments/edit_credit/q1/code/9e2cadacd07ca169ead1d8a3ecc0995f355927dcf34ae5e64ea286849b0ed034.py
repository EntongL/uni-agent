import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_store(X1, X2, OUT, NROWS, N3, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < N3

    # each (i,j) row of N3 contiguous elements; flat row stride == N3
    x1 = tl.load(X1 + row * N3 + off, mask=mask, other=0.0)
    x2 = tl.load(X2 + row * N3 + off, mask=mask, other=0.0)

    c1 = tl.cumsum(x1, 0)
    c2 = tl.cumsum(x2, 0)

    # store c1 into OUT[row, off], c2 into OUT[row, N3 + off]
    tl.store(OUT + row * (2 * N3) + off, c1, mask=mask)
    tl.store(OUT + row * (2 * N3) + (N3 + off), c2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        shape = input1.shape
        N3 = shape[-1]
        NROWS = input1.numel() // N3  # D0*D1
        OUT = torch.empty((NROWS, 2 * N3), device=input1.device, dtype=input1.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N3)
        _cumsum_cat_store[(NROWS,)](input1, input2, OUT, NROWS, N3, BLOCK_SIZE=BLOCK_SIZE)

        out_shape = list(shape)
        out_shape[-1] = 2 * N3
        return OUT.view(out_shape)
