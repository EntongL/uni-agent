import torch
import triton
import triton.language as tl


@triton.jit
def _clip_deg2rad_kernel(x_ptr, out_ptr, n_elements,
                         clip_min, clip_max, degrees,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = tl.maximum(x, clip_min)
    x = tl.minimum(x, clip_max)
    x = x * degrees
    # deg2rad: x * pi / 180
    x = x * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr + offsets, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, clip_max, degrees):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.degrees = degrees

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_deg2rad_kernel[grid](
            x, out, n_elements,
            self.clip_min, self.clip_max, self.degrees,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
