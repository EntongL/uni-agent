import torch
import triton
import triton.language as tl


@triton.jit
def _tril_diag_kernel(x_ptr, out_ptr, rows, cols, offset, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # diagonal index for this program: i = j = pid
    # element on the offset-diagonal: x[i, i + offset]
    # valid when 0 <= i < rows and 0 <= i + offset < cols
    i = pid
    j = i + offset
    valid = (i < rows) & (j < cols) & (j >= 0)
    val = tl.load(x_ptr + i * cols + j, mask=valid, other=0.0)
    tl.store(out_ptr + i, val, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int, offset: int = 0):
        super().__init__()
        self.size = size
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape
        # number of valid diagonal elements
        # i in [0, rows), j = i + offset in [0, cols)
        lo = max(0, -self.offset)
        hi = min(rows, cols - self.offset)
        n = max(0, hi - lo)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n > 0:
            grid = (n,)
            _tril_diag_kernel[grid](x, out, rows, cols, self.offset, BLOCK=1)
        return out
