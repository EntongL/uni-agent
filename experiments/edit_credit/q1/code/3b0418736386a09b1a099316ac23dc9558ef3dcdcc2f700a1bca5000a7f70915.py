import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_rows, dim, BLOCK: tl.constexpr):
    # Each program handles one row (a 1D reduction along `dim`).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for r in range(pid, n_rows, nprog):
        row_base = x_ptr + r * dim
        # Pass 1: find the row max.
        row_max = -float("inf")
        for off in range(0, dim, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < dim
            vals = tl.load(row_base + idx, mask=mask, other=-float("inf"))
            row_max = tl.maximum(row_max, tl.max(vals, axis=0))
        # Pass 2: exponentiate, accumulate the denominator.
        denom = 0.0
        for off in range(0, dim, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < dim
            vals = tl.load(row_base + idx, mask=mask, other=-float("inf"))
            e = tl.exp(vals - row_max)
            denom += tl.sum(e, axis=0)
        # Pass 3: write out the normalized probabilities.
        out_base = out_ptr + r * dim
        for off in range(0, dim, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < dim
            vals = tl.load(row_base + idx, mask=mask, other=-float("inf"))
            e = tl.exp(vals - row_max)
            tl.store(out_base + idx, e / denom, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        dim = x.shape[1]
        grid = (256,)
        softmax_kernel[grid](x, out, n_rows, dim, BLOCK=1024, num_warps=8)
        return out
