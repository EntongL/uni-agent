import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(Xp, Yp, Op, n_elements, z_scalar, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask)
    y = tl.load(Yp + offs, mask=mask)
    mn = tl.minimum(x, y)
    res = tl.log2(mn + z_scalar)
    tl.store(Op + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        op = torch.empty_like(x)

        # z may arrive as a python scalar or a 0-dim tensor.
        if isinstance(z, torch.Tensor):
            z_scalar = float(z.detach().reshape(-1)[0].item())
        else:
            z_scalar = float(z)

        n_elements = x.numel()
        BLOCK_SIZE = 1024

        # Moderate element count (128*64*64 = 524288): plain cdiv grid, no min() wrap.
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, op, n_elements, z_scalar, BLOCK_SIZE=BLOCK_SIZE)
        return op
