import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_matrix_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is a 1-D vector of length N. out is an N x N diagonal matrix.
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < N) & (cols[None, :] < N)
    diag_mask = (rows == cols) & mask
    x = tl.load(x_ptr + rows, mask=rows < N, other=0.0)
    y = tl.exp(x) - 1.0
    vals = tl.where(rows[:, None] == cols[None, :], y[:, None], 0.0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n, n), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (1,)
        _expm1_diag_matrix_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
