import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cos_kernel(x_ptr, out_ptr, n_elements,
                     clip_value, cos_min, cos_max,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # clip to [-clip_value, clip_value]
    x = tl.maximum(tl.minimum(x, clip_value), -clip_value)
    # clip to [cos_min, cos_max]
    x = tl.maximum(tl.minimum(x, cos_max), cos_min)
    y = tl.cos(x)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, cos_min, cos_max):
        super().__init__()
        self.clip_value = clip_value
        self.cos_min = cos_min
        self.cos_max = cos_max

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_cos_kernel[grid](
            x, out, n_elements,
            self.clip_value, self.cos_min, self.cos_max,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
