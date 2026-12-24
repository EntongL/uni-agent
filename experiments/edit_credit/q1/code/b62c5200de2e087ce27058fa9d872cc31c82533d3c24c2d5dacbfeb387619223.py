import torch
import triton
import triton.language as tl


@triton.jit
def _floor_sigmoid_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    x = tl.load(X + offsets, mask=mask)
    xf = tl.floor(x)
    # sigmoid numerically stable
    pos = xf >= 0
    zx = tl.where(pos, 0.0, xf)
    zexp = tl.exp(-tl.abs(xf))
    out = tl.where(pos, 1.0 / (1.0 + zexp), zexp / (1.0 + zexp))
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        total = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _floor_sigmoid_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
