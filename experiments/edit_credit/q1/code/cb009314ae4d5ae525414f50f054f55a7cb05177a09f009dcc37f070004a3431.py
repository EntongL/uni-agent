import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    x_ptr,          # (R, C, K) contiguous
    out_ptr,        # (R, C) contiguous
    C,              # cols (result dim1)
    K,              # prod reduction dim
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    # vectorized gather along reduction dim K for this (row, col)
    k = tl.arange(0, BLOCK_K)
    mask_k = k < K
    base = (row * C + col) * K
    vals = tl.load(x_ptr + base + k, mask=mask_k, other=1.0)

    # tree product: repeatedly fold pairs by multiplying across a split axis
    # reshape BLOCK_K -> [BLOCK_K // 2, 2], multiply lanes, take first lane
    # iterate while width > 1
    n: tl.constexpr = BLOCK_K
    half = n // 2
    while half >= 1:
        # vals has shape [2*half]; reshape to [half, 2] and product along axis 1
        v2 = tl.reshape(vals, (half, 2))
        a = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 0, v2, 1.0), 1)
        b = tl.sum(tl.where(tl.arange(0, 2)[None, :] == 1, v2, 1.0), 1)
        vals = a * b
        half = half // 2

    prod = tl.sum(vals)

    keep = col <= row
    prod = tl.where(keep, prod, 0.0)
    tl.store(out_ptr + row * C + col, prod)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        self_dim = self.dim
        if x.dim() == 3:
            R, C, K = x.shape
            x2 = x  # (R, C, K)
        elif x.dim() == 2:
            R, C = x.shape
            K = 1
            x2 = x.unsqueeze(-1)
        else:
            return torch.prod(torch.tril(x), dim=self_dim)

        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        BLOCK_K = _next_pow2(max(2, K))
        _prod_tril_kernel[(R, C)](x2, out, C, K, BLOCK_K=BLOCK_K)
        return out
