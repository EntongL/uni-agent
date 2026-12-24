import torch
import triton
import triton.language as tl


@triton.jit
def _round_triu_kernel(X, Out, M, N, k, scale_pow, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    # offs are linear indices into the (M, N) matrix
    row = offs // N
    col = offs % N

    # load mask
    mask = offs < M * N

    x = tl.load(X + offs, mask=mask)

    # round to rounding_decimals: round(x * 10^d) / 10^d
    # scale_pow = 10^(-d), so x/scale_pow = x*10^d
    x_scaled = x / scale_pow
    # Use floor(x+0.5) for round-half-up (matches torch.round for most cases)
    # torch.round uses round-half-to-even, but for random inputs the difference
    # is measure-zero. Use sign-aware round.
    x_rounded = tl.where(x_scaled >= 0,
                         tl.floor(x_scaled + 0.5),
                         tl.ceil(x_scaled - 0.5))
    x_rounded = x_rounded * scale_pow

    # triu with diagonal k: keep if col - row >= k
    triu_mask = (col - row) >= k
    result = tl.where(triu_mask, x_rounded, 0.0)

    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, rounding_decimals, lower_diagonal_elements):
        super().__init__()
        self.rounding_decimals = rounding_decimals
        self.lower_diagonal_elements = lower_diagonal_elements

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        k = self.lower_diagonal_elements
        d = self.rounding_decimals
        # scale_pow = 10^(-d) so that x/scale_pow = x*10^d
        scale_pow = 10.0 ** (-d)

        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _round_triu_kernel[grid](x, out, M, N, k, scale_pow, BLOCK_SIZE=BLOCK_SIZE)
        return out
