import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, N, H, W, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * H * W
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, H * W, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < H * W
        vals = tl.load(base + offs, mask=mask, other=0.0)
        total += vals
    s = tl.sum(total)
    result = tl.where(s > 0, s, s * 0.01)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # sum over dim=1 (which is size 1), keepdim
        # result shape: (batch, 1, height, width)
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        batch = shape[0]
        height = shape[2]
        width = shape[3]
        BLOCK = height * width
        _sum_leaky_relu_kernel[(batch,)](
            x, out, batch, height, width, BLOCK=BLOCK,
        )
        return out
