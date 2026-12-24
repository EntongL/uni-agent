import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l1norm_kernel(x_ptr, out_ptr, dim, n_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    base = row * dim
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, dim, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < dim
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        total += tl.abs(vals)
    s = tl.sum(total) / dim
    for start in range(0, dim, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < dim
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        out = vals / s
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows, dim = x.shape
        out = torch.empty_like(x)
        grid = (n_rows,)
        _l1norm_kernel[grid](x, out, dim, n_rows, BLOCK=1024)
        return out
