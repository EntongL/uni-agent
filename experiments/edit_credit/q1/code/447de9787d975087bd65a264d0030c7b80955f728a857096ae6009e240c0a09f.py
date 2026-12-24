import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_f32(x):
    # Digamma via asymptotic expansion with shift for convergence
    # psi(x) = psi(x + n) - sum_{k=0}^{n-1} 1/(x+k)
    # Asymptotic: psi(y) ~ log(y) - 1/(2y) - B2/(2y^2) + B4/(4y^4) - B6/(6y^6) + ...
    n_shift = 8
    y = x + n_shift
    result = tl.log(y) - 0.5 / y
    y2 = y * y
    result = result - (1.0 / 6.0) / (2.0 * y2)
    result = result + (1.0 / 30.0) / (4.0 * y2 * y2)
    result = result - (1.0 / 42.0) / (6.0 * y2 * y2 * y2)
    result = result + (1.0 / 30.0) / (8.0 * y2 * y2 * y2 * y2)
    # Subtract shift terms: psi(x) = psi(x+8) - sum_{k=0}^{7} 1/(x+k)
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
    return result


@triton.jit
def digamma_cumsum_kernel(
    x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # Load as float64, cast to float32 for computation
    x_f64 = tl.load(x_ptr + offs, mask=mask, other=1.0)
    x = x_f64.to(tl.float32)
    d = _digamma_f32(x)
    # Inclusive prefix sum via 2D triangular mask (works in f32)
    row = tl.arange(0, BLOCK_SIZE)[:, None]
    col = tl.arange(0, BLOCK_SIZE)[None, :]
    tri_mask = (col <= row) & (col < n)
    d_row = tl.broadcast_to(d[None, :], (BLOCK_SIZE, BLOCK_SIZE))
    result = tl.sum(tl.where(tri_mask, d_row, 0.0), axis=1)
    tl.store(out_ptr + offs, result.to(tl.float64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (1,)
        digamma_cumsum_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
