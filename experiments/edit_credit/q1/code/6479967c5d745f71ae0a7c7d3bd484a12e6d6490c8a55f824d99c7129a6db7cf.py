import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, diagonal, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0)
    # logical_not: nonzero -> 0, zero -> 1
    not_x = tl.where(x != 0, 0, 1)
    # tril with given diagonal: keep where col <= row + diagonal
    keep = cols <= (row + diagonal)
    out = tl.where(keep, not_x, 0)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        block = triton.next_power_of_2(n)
        _logical_not_tril_kernel[(n,)](
            x, out, n, self.input_dim, BLOCK=block
        )
        return out
