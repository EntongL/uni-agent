import torch
import triton
import triton.language as tl


@triton.jit
def _col0(v2, W2: tl.constexpr):
    # v2 shape (H, 2); return column 0 as shape (H,)
    sel = (tl.arange(0, W2)[None, :] == 0).to(v2.dtype)
    return tl.sum(v2 * sel, 1)


@triton.jit
def _col1(v2, W2: tl.constexpr):
    # v2 shape (H, 2); return column 1 as shape (H,)
    sel = (tl.arange(0, W2)[None, :] == 1).to(v2.dtype)
    return tl.sum(v2 * sel, 1)


@triton.jit
def _prod_tril_kernel(
    x_ptr,          # (R, C, K) contiguous
    out_ptr,        # (R, C) contiguous
    C,              # cols (result dim1)
    K,              # prod reduction dim
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    k = tl.arange(0, BLOCK_K)
    mask_k = k < K
    base = (row * C + col) * K
    vals = tl.load(x_ptr + base + k, mask=mask_k, other=1.0)

    # unrolled tree product over STAGES folds (2**STAGES == BLOCK_K)
    width: tl.constexpr = BLOCK_K
    for _s in tl.static_range(STAGES):
        H: tl.constexpr = width // 2
        v2 = tl.reshape(vals, (H, 2))
        c0 = _col0(v2, 2)
        c1 = _col1(v2, 2)
        vals = c0 * c1
        width = H

    prod = tl.sum(vals)

    keep = col <= row
    prod = tl.where(keep, prod, 0.0)
    tl.store(out_ptr + row * C + col, prod)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _log2(n):
    r = 0
    while (1 << r) < n:
        r += 1
    return r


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
        BLOCK_K = max(2, _next_pow2(max(2, K)))
        STAGES = _log2(BLOCK_K)
        _prod_tril_kernel[(R, C)](x2, out, C, K, BLOCK_K=BLOCK_K, STAGES=STAGES)
        return out
