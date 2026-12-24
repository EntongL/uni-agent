import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def argmin_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # one program per output row; each program reduces over N elements
    # keep the first (smallest index) minimum
    best_val = tl.full((), float("inf"), tl.float32)
    best_idx = tl.full((), 0, tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + offs, mask=mask, other=float("inf")).to(tl.float32)
        idxs = offs.to(tl.int32)
        # combine (value, index) lexicographically: lower value wins, ties -> lower index
        better = (vals < best_val) | ((vals == best_val) & (idxs < best_idx))
        block_val = tl.min(vals)
        block_idx = tl.min(tl.where(vals == block_val, idxs, 2147483647))
        new_better = (block_val < best_val) | ((block_val == best_val) & (block_idx < best_idx))
        best_val = tl.where(new_better, block_val, best_val)
        best_idx = tl.where(new_better, block_idx, best_idx)
    tl.store(out_ptr, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        ndim = x.dim()
        shape = list(x.shape)
        outer = 1
        for i in range(dim):
            outer *= shape[i]
        N = shape[dim]
        inner = 1
        for i in range(dim + 1, ndim):
            inner *= shape[i]
        out_shape = shape[:dim] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        total = outer * inner
        grid = (total,)
        argmin_kernel[grid](x, out, N, BLOCK=1024)
        return out
