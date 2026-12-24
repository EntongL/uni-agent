import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_elementwise(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    out = tl.where(r > 0.5, r, r * 2.0)
    tl.store(Y + offsets, out, mask=mask)


_BLOCK_ELEMS = 256


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.reshape(-1).contiguous()
        out_flat = torch.empty_like(xf)
        n_elements = xf.numel()
        grid = (triton.cdiv(n_elements, _BLOCK_ELEMS),)
        _relu_where_elementwise[grid](xf, out_flat, n_elements, BLOCK_SIZE=_BLOCK_ELEMS)
        return out_flat.reshape(x.shape)
