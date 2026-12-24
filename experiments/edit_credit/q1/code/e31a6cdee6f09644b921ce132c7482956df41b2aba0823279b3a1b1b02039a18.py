import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def l2norm_kernel(in_ptr, out_ptr, dim, BLOCK_SIZE: tl.constexpr):
    # One program handles one row (dim elements).
    row = tl.program_id(0)
    base = in_ptr + row.to(tl.int64) * dim
    out_base = out_ptr + row.to(tl.int64) * dim

    # Accumulate sum of squares over the row in tiles.
    ssq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, dim, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < dim
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        ssq += x * x
    norm = tl.sqrt(tl.sum(ssq, axis=0)) + 1e-12

    # Second pass: divide each element by the norm.
    for off in range(0, dim, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < dim
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x.to(tl.float32) / norm).to(x.dtype)
        tl.store(out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        out = torch.empty_like(src)
        batch = src.shape[0]
        dim = src.shape[1]
        grid = (batch,)
        l2norm_kernel[grid](src, out, dim, BLOCK_SIZE=4096)
        return out
