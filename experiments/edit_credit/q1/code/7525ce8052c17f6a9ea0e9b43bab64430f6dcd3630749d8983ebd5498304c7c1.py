import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_matrix_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # x: 1D length n. out: n x n diagonal matrix with expm1(x) on the diagonal.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.load(x_ptr + row)
    diag = tl.exp(val) - 1.0
    is_diag = offs == row
    result = tl.where(is_diag, diag, 0.0)
    tl.store(out_ptr + row * n + offs, result, mask=mask)


@triton.jit
def _expm1_diag_vector_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # x: 2D n x n. out: 1D length n diagonal of expm1(x).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs * (n + 1), mask=mask, other=0.0)
    result = tl.exp(vals) - 1.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            n = x.shape[0]
            out = torch.empty(n, n, device=x.device, dtype=x.dtype)
            _expm1_diag_matrix_kernel[(n,)](x, out, n, BLOCK=triton.next_power_of_2(n), num_warps=4)
            return out
        else:
            n = x.shape[0]
            out = torch.empty(n, device=x.device, dtype=x.dtype)
            _expm1_diag_vector_kernel[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256, num_warps=4)
            return out
