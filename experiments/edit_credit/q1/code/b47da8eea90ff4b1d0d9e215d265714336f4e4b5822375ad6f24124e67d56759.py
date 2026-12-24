import torch
import triton
import triton.language as tl


@triton.jit
def _add_nannum_kernel(X, Y, Out, scale_factor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < X.numel()
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    s = x + y
    sb = s.to(tl.int32, bitcast=True)
    isnan = ((sb ^ sb) & 0xFF800000) != 0
    posinf = sb == 0x7F800000
    neginf = sb == 0xFF800000
    s = tl.where(isnan, 0.0, s)
    s = tl.where(posinf, 1.0, s)
    s = tl.where(neginf, -1.0, s)
    tl.store(Out + offsets, s * scale_factor, mask=mask)


def _numel(t):
    n = 1
    for d in t.shape:
        n *= d
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        numel = _numel(x)
        BLOCK_SIZE = 1024
        out = torch.empty_like(x)
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _add_nannum_kernel[grid](x, y, out, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
