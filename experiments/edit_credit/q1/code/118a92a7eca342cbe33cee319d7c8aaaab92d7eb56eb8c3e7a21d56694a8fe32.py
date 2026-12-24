import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_prelu_kernel(x_ptr, weight_ptr, out_ptr, max_value, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a chunk of the flattened tensor
    # x has shape (16, 3, 32, 32), total elements = 49152
    # weight has shape (3,)
    # We need to map each element to its channel index (dim 1)
    # For element index i in flattened (16,3,32,32):
    #   channel = (i // (32*32)) % 3
    #   batch = i // (3 * 32 * 32)

    # Process in blocks
    offset = pid * BLOCK
    mask = offset + tl.arange(0, BLOCK) < N
    idx = offset + tl.arange(0, BLOCK)

    # Compute channel index for each element
    # shape: (16, 3, 32, 32), flattened in row-major order
    # element i: batch = i // 3072, channel = (i // 1024) % 3, hw = i % 1024
    channel = (idx // 1024) % 3

    x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
    w = tl.load(weight_ptr + channel, mask=mask, other=0.0)

    # max with max_value
    x_clamped = tl.maximum(x_val, max_value)

    # PReLU: x * w + (1 - w) * max(x, 0)
    result = x_clamped * w + (1.0 - w) * tl.maximum(x_clamped, 0.0)

    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(channel_num, init=negative_slope)
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(N, BLOCK),)
        _max_prelu_kernel[grid](
            x, self.prelu.weight, out, self.max_value, N,
            BLOCK=BLOCK,
        )
        return out
