import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program builds the full N x N diagonal matrix.
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + cols, mask=mask, other=0.0)
    diag = tl.exp(x) - 1.0
    rows = tl.arange(0, BLOCK)
    result = tl.where(rows[:, None] == cols[None, :], diag[None, :], 0.0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result,
             mask=mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n, n), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (1,)
        _expm1_diag_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
