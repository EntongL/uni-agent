import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(x_ptr, out_ptr, num_channels, height, width, threshold):
    batch = tl.program_id(0)
    base = x_ptr + batch * num_channels * height * width
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for c in range(num_channels):
        ch_base = base + c * height * width
        for i in range(0, height * width, 1024):
            offs = i + tl.arange(0, 1024)
            mask = offs < height * width
            vals = tl.load(ch_base + offs, mask=mask, other=float('-inf'))
            vals = tl.minimum(tl.maximum(vals, 0.0), threshold)
            # track max within this tile
            tile_max = tl.max(vals)
            if tile_max > best_val:
                # find index of max within tile (first occurrence)
                idx_in_tile = tl.argmax(vals, axis=0)
                best_val = tile_max
                best_idx = c * height * width + i + idx_in_tile
    tl.store(out_ptr + batch, best_idx)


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
        out = torch.empty(batch_size, dtype=torch.int64, device=x.device)
        grid = (batch_size,)
        _relu6_argmax_kernel[grid](
            x, out, self.num_channels, height, width, self.relu6_threshold,
        )
        return out
