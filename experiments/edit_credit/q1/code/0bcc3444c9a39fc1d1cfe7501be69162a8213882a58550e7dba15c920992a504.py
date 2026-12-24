import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, H, W, BLOCK_H: tl.constexpr):
    n = tl.program_id(0)
    k = tl.program_id(1)
    # k in [0, H): column index along height
    # n in [0, N): batch index
    # reduce over i in [0, W)
    base = X + (n * N + 0) * 0  # placeholder
    # x shape (N, H, W); element (n, i, k) at n*H*W + i*W + k
    row = tl.arange(0, BLOCK_H)
    mask = row < W
    vals = tl.load(X + n * H * W + row * W + k, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(Out + k * N + n, m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x: (N, H, W); max over dim=2 (W), then einsum ijk->kj gives (H, N)
        x = x.contiguous()
        N, H, W = x.shape
        out = torch.empty((H, N), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(W)
        grid = (N, H)
        _max_einsum_kernel[grid](x, out, N, H, W, BLOCK_H=BLOCK_H)
        return out
