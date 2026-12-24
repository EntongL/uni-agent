import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_matrix_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    diag_mask = (offs == row) & mask
    x = tl.load(x_ptr + row)
    val = tl.where(diag_mask, tl.exp(x) - 1.0, 0.0)
    tl.store(out_ptr + row * N + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, n, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        _expm1_diag_matrix_kernel[(n,)](x, out, n, BLOCK=BLOCK)
        return out
