import torch
import triton
import triton.language as tl


@triton.jit
def _amax_floor_kernel(x_ptr, out_ptr, C, H, W, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * C + c) * H * W
    total = H * W
    acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for hw in range(0, total, BLOCK_HW):
        offs = hw + tl.arange(0, BLOCK_HW)
        mask = offs < total
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, vals)
    result = tl.floor(tl.max(acc))
    tl.store(out_ptr + b * C + c, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 4:
            B, C, H, W = shape
        else:
            B, C = shape
            H = W = 1
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
        BLOCK_HW = 1024
        grid = (B, C)
        _amax_floor_kernel[grid](x, out, C, H, W, BLOCK_HW=BLOCK_HW)
        return out
