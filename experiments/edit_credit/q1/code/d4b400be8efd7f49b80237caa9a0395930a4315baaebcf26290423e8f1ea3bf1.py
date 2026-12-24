import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sort_relu6_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('inf'))
    # in-place insertion sort over the block
    for i in tl.range(1, BLOCK):
        key = tl.where(offs == i, x, 0.0)
        # shift elements greater than key to the right
        # find position: count of elements before i that are <= key
        # simple approach: bubble the key left
        j = i - 1
        while j >= 0:
            # value at position j
            val_j = tl.sum(tl.where(offs == j, x, 0.0))
            if val_j > key:
                # move val_j to position j+1
                x = tl.where(offs == (j + 1), val_j, x)
                # move key to position j
                x = tl.where(offs == j, key, x)
                j = j - 1
            else:
                break
        # place key at final position (j+1) if it moved
        # (already handled in loop; if no move, key stays at i)
    result = tl.minimum(tl.maximum(x, 0.0), 6.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _sort_relu6_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
