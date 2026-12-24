import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(x_ptr, out_ptr, num_channels, height, width, threshold):
    batch = tl.program_id(0)
    base = x_ptr + batch * num_channels * height * width
    best_val = tl.full([1], -float('inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for c in range(num_channels):
        # load the whole channel plane (height*width elements)
        plane = base + c * height * width
        # load as a 2D tile of [height, width]
        h_idx = tl.arange(0, height)
        w_idx = tl.arange(0, width)
        vals = tl.load(plane + h_idx[:, None] * width + w_idx[None, :])
        vals = tl.minimum(tl.maximum(vals, 0.0), threshold)
        # find max within this channel
        ch_max = tl.max(vals)
        if ch_max > best_val:
            best_val = ch_max
            # index of max within channel (flattened)
            flat = tl.reshape(vals, (height * width,))
            max_flat = tl.max(flat)
            # argmax: first index where flat == max_flat
            eq = (flat == max_flat).to(tl.int32)
            # argmax via cumulative: index of first 1
            cum = tl.cumsum(eq, 0)
            first_idx = tl.min(tl.where(eq == 1, tl.arange(0, height * width), height * width))
            best_idx = first_idx
    # output is just the channel index (argmax over dim=1)
    tl.store(out_ptr + batch, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = relu6_threshold

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty(batch_size, device=x.device, dtype=torch.int64)
        grid = (batch_size,)
        _relu6_argmax_kernel[grid](
            x, out, self.num_channels, height, width, self.relu6_threshold,
        )
        return out
