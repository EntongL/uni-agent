import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    out_base = out_ptr + row * n_cols

    # First pass: numerically stable running max + running sum of exp(x - max).
    m = tl.full((), float("-inf"), dtype=tl.float32)
    l = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        new_m = tl.maximum(m, tl.max(x, axis=0))
        # Rescale the accumulated sum when the running max increases.
        l = l * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    # Second pass: write exp(x - max) / sum.
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / l
        tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK_SIZE = 4096
        grid = (n_rows,)
        softmax_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=8)
        return out
