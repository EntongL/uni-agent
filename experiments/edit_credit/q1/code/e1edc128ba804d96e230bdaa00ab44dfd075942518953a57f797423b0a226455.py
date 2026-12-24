import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, n, diagonal):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # tril keeps elements where row - col >= -diagonal, i.e. col <= row + diagonal
    if col <= row + diagonal:
        val = tl.load(x_ptr + row * n + col)
        tl.store(out_ptr + row * n + col, val == 0)
    else:
        tl.store(out_ptr + row * n + col, 0)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        grid = (n, n)
        _logical_not_tril_kernel[grid](x, out, n, self.input_dim)
        return out
