import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Digamma via asymptotic expansion: psi(x) ~ log(x) - 1/(2x) - sum B_{2k}/(2k x^{2k})
    # Valid for x > 0. For small x we use recurrence: psi(x+1) = psi(x) + 1/x
    # Shift x up by adding a constant until x is large enough, then apply asymptotic.
    # psi(x) = psi(x + n) - sum_{k=0}^{n-1} 1/(x+k)
    # We shift by 8 to ensure good convergence.
    n_shift = 8
    y = x + n_shift
    # Asymptotic expansion for psi(y) where y >= 8+1=9
    result = tl.log(y) - 0.5 / y
    y2 = y * y
    result = result - (1.0 / 6.0) / (2.0 * y2)
    result = result + (1.0 / 30.0) / (4.0 * y2 * y2)
    result = result - (1.0 / 42.0) / (6.0 * y2 * y2 * y2)
    result = result + (1.0 / 30.0) / (8.0 * y2 * y2 * y2 * y2)
    # Subtract the shift terms: psi(x) = psi(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    result = result - 1.0 / (x + 0)
    result = result - 1.0 / (x + 1)
    result = result - 1.0 / (x + 2)
    result = result - 1.0 / (x + 3)
    result = result - 1.0 / (x + 4)
    result = result - 1.0 / (x + 5)
    result = result - 1.0 / (x + 6)
    result = result - 1.0 / (x + 7)
    return result


@triton.jit
def digamma_cumsum_kernel(
    x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    d = _digamma(x)
    # Manual cumulative sum: for each position i, sum d[0..i]
    # Use a loop-based approach to avoid tl.cumsum (which doesn't support f64)
    # Since BLOCK_SIZE is small, we can do this with a serial loop
    # But Triton doesn't support scalar loops easily over tensor elements.
    # Alternative: use the fact that cumsum[i] = sum_{j<=i} d[j]
    # We can compute this via a matrix trick: create a lower-triangular mask
    # and do a masked sum.
    # For BLOCK_SIZE elements, create a BLOCK_SIZE x BLOCK_SIZE comparison
    # row_idx >= col_idx means col contributes to row's cumsum
    row = tl.arange(0, BLOCK_SIZE)[:, None]
    col = tl.arange(0, BLOCK_SIZE)[None, :]
    tri_mask = col <= row
    # d_expanded: [1, BLOCK_SIZE]
    d_row = tl.broadcast_to(d[None, :], (BLOCK_SIZE, BLOCK_SIZE))
    # masked sum along axis 1
    result = tl.sum(tl.where(tri_mask, d_row, 0.0), axis=1)
    tl.store(out_ptr + offs, result, mask=mask)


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
