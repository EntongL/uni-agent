import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return a * b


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

    k = tl.arange(0, BLOCK_K)
    mask_k = k < K
    base = (row * C + col) * K
    vals = tl.load(x_ptr + base + k, mask=mask_k, other=1.0)

    # vectorized associative product reduction over axis 0
    prod = tl.reduce(vals, 0, _mul)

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
        BLOCK_K = _next_pow2(max(1, K))
        _prod_tril_kernel[(R, C)](x2, out, C, K, BLOCK_K=BLOCK_K)
        return out
