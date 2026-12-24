import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_channel_kernel(x_flat_ptr, w_ptr, y_ptr, hw, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    x = tl.load(x_flat_ptr + offsets, mask=mask)
    # channel = offset // hw  (x is flattened as (N*C, H*W))
    channel = (offsets // hw).to(tl.int32)
    w = tl.load(w_ptr + channel, mask=mask)
    y = tl.where(x > 0, x, w * x)
    tl.store(y_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)
        # Capture the Parameters directly; some torch versions expose a
        # `weight` method on PReLU that can shadow the Parameter attribute.
        self.w1 = self.prelu1._parameters["weight"]
        self.w2 = self.prelu2._parameters["weight"]

    def forward(self, x):
        x = self._apply(x, self.w1)
        x = self._apply(x, self.w2)
        return x

    def _apply(self, x, weight):
        n, c, h, w = x.shape
        x_flat = x.reshape(n * c, h * w)
        y = torch.empty_like(x_flat)
        out = y.view(n, c, h, w)

        total = x_flat.numel()
        if total == 0:
            return out

        block = 1024
        grid = (triton.cdiv(total, block),)
        _prelu_channel_kernel[grid](
            x_flat, weight, y, h * w, total, BLOCK_SIZE=block
        )
        return out
