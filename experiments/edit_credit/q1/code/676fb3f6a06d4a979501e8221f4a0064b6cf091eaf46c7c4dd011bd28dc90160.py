import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_elu_kernel(x_ptr, out_ptr, K, BLOCK: tl.constexpr):
    # Each program handles one row of K elements.
    # pid = row index
    pid = tl.program_id(0)
    row_start = pid * K
    # Load the row
    row = tl.load(x_ptr + row_start + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < K, other=-float('inf'))

    # Iterative selection: find max, apply ELU, store, remove
    remaining = row
    for i in range(K):
        cur_max = tl.max(remaining)
        elu_val = tl.where(cur_max > 0, cur_max, tl.exp(cur_max) - 1)
        tl.store(out_ptr + row_start + i, elu_val)
        # Remove one instance of cur_max (set to -inf)
        remaining = tl.where(remaining == cur_max, -float('inf'), remaining)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        K = self.k  # 128
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)

        BLOCK = 128
        _topk_elu_kernel[(rows,)](x, out, K, BLOCK=BLOCK)

        return out
