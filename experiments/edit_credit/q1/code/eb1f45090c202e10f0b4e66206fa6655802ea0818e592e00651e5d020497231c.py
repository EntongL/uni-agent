import torch
import triton
import triton.language as tl


@triton.jit
def _neg_clip_kernel(X, Y, clip_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    neg_x = -x
    # clip to [-clip_value, clip_value]
    lo = -clip_value
    hi = clip_value
    clipped = tl.minimum(tl.maximum(neg_x, lo), hi)
    tl.store(Y + block_offset, clipped, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value):
        super(ModelNew, self).__init__()
        self.clip_value = clip_value

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_clip_kernel[grid](x, y, self.clip_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
