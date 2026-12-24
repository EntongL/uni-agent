import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program computes the full N x N diagonal matrix.
    # out[i, j] = expm1(x[i]) if i == j else 0
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < N) & (cols[None, :] < N)
    x = tl.load(x_ptr + rows, mask=rows < N, other=0.0)
    diag_vals = tl.exp(x) - 1.0
    matrix = tl.where(rows[:, None] == cols[None, :], diag_vals[:, None], 0.0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], matrix, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, n, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _expm1_diag_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
