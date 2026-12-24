import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, N, DIAG, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK
    cols = col_off + tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(X + row * N + cols, mask=mask, other=0)
    result = (vals == 0)
    # keep element only if row - col >= -DIAG  => col <= row + DIAG
    keep = (cols <= row + DIAG) & mask
    out = tl.where(keep, result, 0)
    tl.store(Out + row * N + cols, out, mask=mask)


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
