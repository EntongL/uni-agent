import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_max_kernel(x_ptr, out_ptr, channels, height, width, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * channels * height * width
    result = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for c in range(channels):
        for h in range(0, height, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < height
            for w in range(0, width, BLOCK):
                woffs = w + tl.arange(0, BLOCK)
                wmask = woffs < width
                ptrs = base + c * height * width + offs[:, None] * width + woffs[None, :]
                vals = tl.load(ptrs, mask=mask[:, None] & wmask[None, :], other=float('-inf'))
                result = tl.maximum(result, tl.max(vals, axis=0))
    tl.store(out_ptr + batch, tl.max(result))


class ModelNew(nn.Module):
    def __init__(self, flatten_shape):
        super().__init__()
        self.flatten_shape = flatten_shape

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch,), device=x.device, dtype=torch.float32)
        BLOCK = 32
        grid = (batch,)
        _flatten_max_kernel[grid](x, out, channels, height, width, BLOCK=BLOCK)
        return out
