import torch
import triton
import triton.language as tl


@triton.jit
def _neg_clip_kernel(x_ptr, out_ptr, clip_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(x_ptr + block_offset, mask=block_mask)
    negx = -x
    cl = tl.minimum(tl.maximum(negx, -clip_value), clip_value)
    tl.store(out_ptr + block_offset, cl, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value):
        super(ModelNew, self).__init__()
        self.clip_value = clip_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_clip_kernel[grid](x, out, self.clip_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
