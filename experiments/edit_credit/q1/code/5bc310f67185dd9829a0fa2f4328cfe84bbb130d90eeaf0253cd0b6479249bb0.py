import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, HW, CHANNELS, N, BLOCK: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: (N, CHANNELS, HW). out: (HW, N). out[k, j] = max_c X[j, c, k]
    k0 = tl.program_id(0) * BLOCK
    off = k0 + tl.arange(0, BLOCK)
    mask = off < HW
    j = tl.arange(0, BLOCK_N)
    mask2 = mask[:, None] & (j[None, :] < N)
    ptr = X + (j[None, :] * CHANNELS + off[:, None]) * HW
    x = tl.load(ptr, mask=mask2, other=float('-inf'))
    res = tl.max(x, axis=1)
    tl.store(Out + off[:, None] * N + j[None, :], res[:, None], mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((HW, N), dtype=x.dtype, device=x.device)
        BLOCK = 64
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(HW, BLOCK),)
        _max_einsum_kernel[(grid)](x, out, HW, C, N, BLOCK, BLOCK_N)
        return out
