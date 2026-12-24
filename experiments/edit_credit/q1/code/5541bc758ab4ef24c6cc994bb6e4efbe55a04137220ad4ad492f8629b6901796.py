import torch
import triton
import triton.language as tl


@triton.jit
def _clip_floor_kernel(x_ptr, out_ptr, n, clip_value, floor_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(x, clip_value)
    y = tl.floor(x + floor_value)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, floor_value):
        super(ModelNew, self).__init__()
        self.clip_value = clip_value
        self.floor_value = floor_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _clip_floor_kernel[grid](
            x, out, n, self.clip_value, self.floor_value, BLOCK=BLOCK
        )
        return out
