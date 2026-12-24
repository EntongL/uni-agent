import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_matrix_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is 1D of length N; out is N x N with expm1(x) on the diagonal, 0 elsewhere
    pid = tl.program_id(0)
    row = pid
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    diag_val = tl.load(x_ptr + row, mask=(row < N), other=0.0)
    y = tl.exp(diag_val) - 1.0
    val = tl.where(offs == row, y, 0.0)
    tl.store(out_ptr + row * N + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, n, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n)
        grid = (n,)
        _expm1_diag_matrix_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
