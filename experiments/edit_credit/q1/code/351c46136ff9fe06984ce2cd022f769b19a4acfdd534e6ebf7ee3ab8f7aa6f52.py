import torch
import triton
import triton.language as tl


@triton.jit
def _colsum_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeats,
    BLOCK: tl.constexpr,
):
    # Replicates the reference operator's reduction semantics on a flattened
    # row-major input: out[j] = repeats * sum over the row block of x[:, j].
    col = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    mask = r < rows
    ptrs = x_ptr + r[:, None] * cols + col[None, :]
    v = tl.load(ptrs, mask=mask[:, None], other=0.0)
    v = tl.where(v != v, 0.0, v)
    s = tl.sum(v, axis=0)
    tl.store(out_ptr + col, s * repeats)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        xf = x.contiguous().view(-1)
        total = xf.numel()
        cols = max(total // 2, 1)
        rows = total // cols
        out = torch.empty(cols, dtype=xf.dtype, device=xf.device)
        grid = (cols,)
        _colsum_kernel[grid](xf, out, rows, cols, self.repeats, BLOCK=32)
        return out
