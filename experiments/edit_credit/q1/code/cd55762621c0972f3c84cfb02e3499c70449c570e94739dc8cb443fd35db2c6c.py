import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, n, diagonal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    cols = col * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n
    vals = tl.load(x_ptr + row * n + cols, mask=mask, other=0)
    result = (vals == 0)
    # tril with diagonal: keep where (row - col) >= -diagonal
    keep = (row - cols) >= -diagonal
    result = tl.where(keep & mask, result, 0)
    tl.store(out_ptr + row * n + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[0]
        BLOCK = 128
        grid = (n, (n + BLOCK - 1) // BLOCK)
        _logical_not_tril_kernel[grid](x, out, n, self.input_dim, BLOCK=BLOCK)
        return out
