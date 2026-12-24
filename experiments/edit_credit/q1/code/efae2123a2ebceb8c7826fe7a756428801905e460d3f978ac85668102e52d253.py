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
        x2 = x.contiguous().view(-1)
        y2 = y.contiguous().view(-1)
        n_elements = x2.numel()
        out = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        z_val = float(z) if not torch.is_tensor(z) else float(z.item())
        _min_log2_kernel[grid](x2, y2, out, z_val, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
