import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(x, out,
                         batch_size, num_channels, height, width,
                         threshold,
                         H_W,  # height * width
                         BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)  # over batch_size * height * width
    # each program handles one (b, h, w) position across all channels
    # We'll loop over channels and find argmax of relu6-applied values.
    # x layout: (batch, channel, height, width)
    # position index within b: hw = h*width + w
    # We map row -> (b, hw)
    b = row // H_W
    hw = row % H_W
    base = b * (num_channels * H_W) + hw  # offset for channel 0 at this hw
    # stride between channels is H_W
    best_val = float("-inf")
    best_idx = 0
    for c in range(num_channels):
        ptr = x + (base + c * H_W)
        val = tl.load(ptr)
        val = tl.minimum(tl.maximum(val, 0.0), threshold)
        # argmax: first occurrence of max (lower index wins on tie)
        if (val > best_val):
            best_val = val
            best_idx = c
    out_ptr = out + row
    tl.store(out_ptr, best_idx)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = relu6_threshold

    def forward(self, x):
        batch_size, num_channels, height, width = x.shape
        out = torch.empty((batch_size, height, width), device=x.device, dtype=torch.int64)
        H_W = height * width
        total_rows = batch_size * H_W
        _relu6_argmax_kernel[(total_rows,)](
            x, out,
            batch_size, num_channels, height, width,
            self.relu6_threshold,
            H_W,
            BLOCK_HW=1,
        )
        return out
