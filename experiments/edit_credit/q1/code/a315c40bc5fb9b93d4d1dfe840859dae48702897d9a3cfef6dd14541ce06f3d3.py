import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_topk_kernel(x_ptr, out_ptr, max_value, k, width, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    vals = tl.minimum(vals, max_value)
    for i in range(k):
        m = tl.max(vals)
        tl.store(out_ptr + row * k + i, m)
        # remove only ONE occurrence of the max (the first argmax position)
        idx = tl.argmax(vals, axis=0)
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, max_value, k):
        super().__init__()
        self.max_value = max_value
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty((batch * height, self.k), device=x.device, dtype=x.dtype)
        BLOCK_W = 128
        _clamp_topk_kernel[(batch * height,)](
            x, out, self.max_value, self.k, width, BLOCK_W=BLOCK_W
        )
        return out.reshape(batch, height, self.k)
