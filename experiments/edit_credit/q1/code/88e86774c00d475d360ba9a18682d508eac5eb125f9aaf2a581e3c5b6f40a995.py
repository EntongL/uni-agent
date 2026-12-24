import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(Xp, Yp, Op, z, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask)
    y = tl.load(Yp + offs, mask=mask)
    m = tl.minimum(x, y)
    res = tl.log2(m + z)
    tl.store(Op + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        y2 = y.reshape(-1)
        n_elements = x2.numel()
        out = torch.empty(x2.shape, dtype=x2.dtype, device=x2.device)
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_log2_kernel[grid](x2, y2, out, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
