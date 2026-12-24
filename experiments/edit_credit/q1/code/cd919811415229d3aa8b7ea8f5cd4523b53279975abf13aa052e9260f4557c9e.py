import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_dropout_kernel(x_ptr, y_ptr, out_ptr, n_elements, p, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    y = tl.load(y_ptr + block_index, mask=block_mask)
    eq = (x == y).to(tl.float32)
    # dropout mask: keep with prob (1-p)
    rand = tl.rand(block_index.to(tl.uint32) + 1u)
    keep = rand > p
    scale = 1.0 / (1.0 - p)
    out = tl.where(keep, eq * scale, 0.0)
    tl.store(out_ptr + block_index, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, dropout_rate):
        super().__init__()
        self.dropout_rate = dropout_rate

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_dropout_kernel[grid](x, y, out, n_elements, self.dropout_rate, BLOCK_SIZE=BLOCK_SIZE)
        return out
