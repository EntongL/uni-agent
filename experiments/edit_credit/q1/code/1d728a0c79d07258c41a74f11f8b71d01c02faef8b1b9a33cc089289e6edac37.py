import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.exp(vals) - 1.0
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _diag_from_2d(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs * (n + 1), mask=mask, other=0.0)
    tl.store(out_ptr + offs, vals, mask=mask)


@triton.jit
def _fill_diag_matrix(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # x is 1D length n; out is n x n diagonal matrix filled with expm1(x)
    pid = tl.program_id(0)
    row = pid
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    # zero out the row
    tl.store(out_ptr + row * n + offs, tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty), mask=mask)
    val = tl.load(x_ptr + row)
    tl.store(out_ptr + row * n + row, tl.exp(val) - 1.0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            n = x.shape[0]
            expm1 = torch.empty(n, device=x.device, dtype=x.dtype)
            _expm1_kernel[(triton.cdiv(n, 256),)](x, expm1, n, BLOCK=256, num_warps=4)
            out = torch.zeros(n, n, device=x.device, dtype=x.dtype)
            _fill_diag_matrix[(n,)](expm1, out, n, BLOCK=256, num_warps=4)
            return out
        else:
            x2 = x.reshape(-1)
            n = x.shape[0]
            expm1 = torch.empty(x2.shape[0], device=x.device, dtype=x.dtype)
            _expm1_kernel[(triton.cdiv(x2.shape[0], 256),)](x2, expm1, x2.shape[0], BLOCK=256, num_warps=4)
            expm1_2d = expm1.reshape(x.shape)
            out = torch.empty(n, device=x.device, dtype=x.dtype)
            _diag_from_2d[(triton.cdiv(n, 256),)](expm1_2d, out, n, BLOCK=256, num_warps=4)
            return out
