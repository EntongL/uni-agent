import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, NCOLS: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * NCOLS
    vals = tl.load(base + tl.arange(0, NCOLS))
    max_val = tl.max(vals)
    # Find first index where val == max_val
    # Use: for each position, if val == max_val, set to its index, else set to a large number
    # Then take min
    idxs = tl.arange(0, NCOLS)
    masked_idx = tl.where(vals == max_val, idxs, NCOLS)
    first_idx = tl.min(masked_idx)
    result = tl.rsqrt((first_idx + 1).to(vals.dtype) + 1e-10)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty(rows, 1, dtype=x.dtype, device=x.device)
        NCOLS = triton.next_power_of_2(cols)
        _argmax_rsqrt_kernel[(rows,)](x, out, NCOLS)
        if self.keepdim:
            return out
        return out.squeeze(-1)
