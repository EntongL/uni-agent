import torch
import triton
import triton.language as tl


@triton.jit
def _tril_diag_kernel(x_ptr, out_ptr, rows, cols, offset, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # main diagonal element: x[i, i]; keep it only if i + offset >= i (i.e. offset >= 0)
    # torch.tril(x, offset) keeps elements where col - row <= offset.
    # On the main diagonal (col == row), the condition is 0 <= offset.
    i = pid
    valid = (i < rows) & (i < cols)
    val = tl.load(x_ptr + i * cols + i, mask=valid, other=0.0)
    keep = valid & (offset >= 0)
    tl.store(out_ptr + i, tl.where(keep, val, 0.0), mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int, offset: int = 0):
        super().__init__()
        self.size = size
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape
        n = min(rows, cols)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n > 0:
            grid = (n,)
            _tril_diag_kernel[grid](x, out, rows, cols, self.offset, BLOCK=1)
        return out
