import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_normalize_kernel(X, Out, D1, D2, D0: tl.constexpr, BLOCK_N: tl.constexpr):
    # X is (D0, 1, D1, D2). Squeeze the size-1 axis -> (D0, D1, D2).
    # Normalize along dim=0 (size D0) of the squeezed tensor.
    pid = tl.program_id(0)
    offs_m = tl.arange(0, D0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < (D1 * D2)
    # Index into the original 4D tensor: [m, 0, h, w]
    idx = offs_m[:, None] * D1 * D2 + offs_n[None, :]
    x = tl.load(X + idx, mask=mask_n[None, :], other=0.0)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    y = x / norm
    tl.store(Out + idx, y, mask=mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        d0, d1, d2 = x.shape[0], x.shape[2], x.shape[3]
        out = torch.empty((d0, d1, d2), dtype=x.dtype, device=x.device)
        BLOCK_N = 64
        grid = (triton.cdiv(d1 * d2, BLOCK_N),)
        _squeeze_normalize_kernel[grid](x, out, d1, d2, D0=d0, BLOCK_N=BLOCK_N)
        return out
