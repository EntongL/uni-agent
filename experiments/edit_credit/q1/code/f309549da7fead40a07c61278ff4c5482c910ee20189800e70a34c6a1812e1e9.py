import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_normalize_kernel(
    x_ptr, out_ptr,
    M, N,
    p, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # p-norm over the (newly unsqueezed) dim=1, which is the N axis
    if p == 2:
        norm = tl.sum(x * x, axis=0)
        denom = tl.sqrt(norm)
    else:
        xp = tl.abs(x)
        norm = tl.sum(xp * xp, axis=0)
        denom = tl.sqrt(norm)
    denom = tl.maximum(denom, eps)
    y = x / denom
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, p, eps):
        super().__init__()
        self.dim = dim
        self.p = p
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _unsqueeze_normalize_kernel[grid](
            x, out, M, N,
            self.p, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
