import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # expm1 of the diagonal element for this row
    diag_val = tl.exp(tl.load(x_ptr + row)) - 1.0
    # place it on the diagonal, zeros elsewhere
    result = tl.where(cols == row, diag_val, 0.0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n, n), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (n,)
        _expm1_diag_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
