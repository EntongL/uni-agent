import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, R, C, BLOCK: tl.constexpr):
    # x shape: (R, MID, C) where MID is reduced. out shape: (R, C)
    row = tl.program_id(0)
    col = tl.program_id(1)
    r = row // C
    c = row % C
    offs = tl.arange(0, BLOCK)
    mask = offs < MID
    base = r * MID * C + c
    vals = tl.load(X + base + offs * C, mask=mask, other=float('inf'))
    m = tl.min(vals, axis=0)
    tl.store(Out + row, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        R = shape[0]
        MID = shape[1]
        C = shape[2]
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(MID)
        _min_mul_kernel[(R * C, 1)](x, out, R, C, MID=MID, BLOCK=BLOCK)
        return out
