import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_kernel(X, OUT, N, K, BLOCK_SIZE: tl.constexpr):
    # Each program handles a chunk of the K output slots.
    # We use a single program (grid=1) that loads all N elements and
    # iteratively extracts the top-K values, applying ELU on the fly.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('-inf'))

    for i in range(K):
        m = tl.max(vals, 0)
        # ELU: x if x > 0 else exp(x) - 1
        elu_m = tl.where(m > 0, m, tl.exp(m) - 1.0)
        tl.store(OUT + i, elu_m)
        # Mask out the found max (all occurrences to handle ties correctly)
        vals = tl.where(vals == m, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous().view(-1)
        N = x_flat.numel()
        K = self.k
        out = torch.empty(K, device=x.device, dtype=x.dtype)

        # Choose BLOCK_SIZE as next power of 2 >= N
        BLOCK_SIZE = triton.next_power_of_2(N)

        _topk_elu_kernel[(1,)](x_flat, out, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
