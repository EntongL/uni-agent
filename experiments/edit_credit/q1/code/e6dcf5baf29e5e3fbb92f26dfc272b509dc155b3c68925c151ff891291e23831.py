import torch
import triton
import triton.language as tl


@triton.jit
def _clip_deg2rad_kernel(x_ptr, out_ptr, n_elements, clip_min, clip_max, degrees,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_min), clip_max)
    result = x * degrees * 3.141592653589793 / 180.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, clip_max, degrees):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.degrees = degrees

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clip_deg2rad_kernel[grid](
            x, out, n_elements, self.clip_min, self.clip_max, self.degrees,
            BLOCK=BLOCK,
        )
        return out
