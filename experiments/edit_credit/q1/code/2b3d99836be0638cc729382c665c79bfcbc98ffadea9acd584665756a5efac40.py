import torch
import triton
import triton.language as tl


@triton.jit
def _lor_tan_kernel(XP, YP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    y = tl.load(YP + offs, mask=mask)
    # logical_or on booleans: nonzero OR nonzero -> bool
    lor = (x | y) != 0
    # tan of bool: True->1.0, False->0.0, in float32
    val = tl.where(lor, 1.0, 0.0).to(tl.float32)
    res = tl.libdevice.tan(val)
    tl.store(OP + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _lor_tan_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
