import torch
import triton
import triton.language as tl


@triton.jit
def _clip_deg2rad_kernel(X, Out, clip_min, clip_max, degrees, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elems
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(tl.minimum(x, clip_max), clip_min)
    # deg2rad(x * degrees) = (x * degrees) * (pi / 180)
    pi_180 = 3.141592653589793 / 180.0
    res = (x * degrees) * pi_180
    tl.store(Out + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, clip_max, degrees):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.degrees = degrees

    def forward(self, x):
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _clip_deg2rad_kernel[grid](
            x, out,
            self.clip_min, self.clip_max, self.degrees,
            total_elems,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
