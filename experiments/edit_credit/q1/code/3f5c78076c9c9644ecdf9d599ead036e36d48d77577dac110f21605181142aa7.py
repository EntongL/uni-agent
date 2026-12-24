import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Out, exponent, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Apply power operation: pow(x, exponent) == exp(exponent * log(x))
    # Replicating torch.pow semantics elementwise for a scalar float exponent.
    xp = tl.math.exp(exponent * tl.math.log(x))
    # Replace infinite values with 0 (torch.where(torch.isinf(x), 0, x)).
    # isinf via signed comparison against +inf / -inf.
    inf_pos = xp == float("inf")
    inf_neg = xp == float("-inf")
    is_inf = inf_pos | inf_neg
    xp = tl.where(is_inf, 0.0, xp)
    tl.store(Out + offsets, xp, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x, out, self.exponent, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
