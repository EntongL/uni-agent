import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_matrix_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is a 1-D vector of length N. out is an N x N diagonal matrix.
    # Each program handles one diagonal index i.
    i = tl.program_id(0)
    if i < N:
        x = tl.load(x_ptr + i)
        y = tl.exp(x) - 1.0
        # Zero out row i and column i, then set the diagonal.
        row_offs = tl.arange(0, BLOCK)
        mask = row_offs < N
        tl.store(out_ptr + i * N + row_offs, tl.zeros([BLOCK], dtype=x.dtype), mask=mask)
        tl.store(out_ptr + i, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n, n), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (n,)
        _expm1_diag_matrix_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
