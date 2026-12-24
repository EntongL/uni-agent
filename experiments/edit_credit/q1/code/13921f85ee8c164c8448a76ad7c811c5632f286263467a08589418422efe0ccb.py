import torch
import triton
import triton.language as tl


@triton.jit
def _clip_deg2rad_kernel(X, OUT, clip_min, clip_max, degrees,
                         total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(tl.minimum(x, clip_max), clip_min)
    x = x * degrees
    # deg2rad: x * pi / 180
    x = x * (3.141592653589793 / 180.0)
    tl.store(OUT + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, clip_max, degrees):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.degrees = degrees

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _clip_deg2rad_kernel[grid](
            x, out, self.clip_min, self.clip_max, self.degrees,
            total_elements, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
