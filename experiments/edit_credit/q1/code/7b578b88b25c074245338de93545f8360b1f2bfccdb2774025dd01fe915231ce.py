import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(x_ptr, out_ptr, M, N, diagonal):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # keep element if col - row >= diagonal  (i.e., col >= row + diagonal)
    if (col - row) >= diagonal:
        val = tl.load(x_ptr + row * N + col)
        tl.store(out_ptr + row * N + col, -val)
    else:
        tl.store(out_ptr + row * N + col, 0)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super(ModelNew, self).__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        _triu_neg_kernel[(M, N)](x, out, M, N, self.diagonal)
        return out
