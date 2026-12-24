import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    # Iteratively find max, apply ELU, store, then mask out.
    # Single program, so no race conditions.
    for i in range(K):
        cur_max = -float('inf')
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            vals = tl.load(x_ptr + idx, mask=mask, other=-float('inf'))
            cur_max = tl.maximum(cur_max, tl.max(vals))
        # ELU: x if x > 0 else exp(x) - 1
        elu_val = tl.where(cur_max > 0, cur_max, tl.exp(cur_max) - 1)
        tl.store(out_ptr + i, elu_val)
        # Mask out this max element by setting to -inf
        for off in range(0, N, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < N
            vals = tl.load(x_ptr + idx, mask=mask, other=0)
            is_max = (vals == cur_max)
            new_vals = tl.where(is_max, -float('inf'), vals)
            tl.store(x_ptr + idx, new_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1)
        N = x_flat.shape[0]
        K = self.k
        out = torch.empty(K, device=x.device, dtype=x.dtype)
        x_copy = x_flat.clone()

        BLOCK = 1024
        _topk_elu_kernel[(1,)](x_copy, out, N, K, BLOCK=BLOCK)

        return out
