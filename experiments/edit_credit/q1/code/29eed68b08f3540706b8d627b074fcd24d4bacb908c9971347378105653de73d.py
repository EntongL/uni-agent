import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(x_ptr, out_ptr, num_channels, height, width, total, threshold):
    # fixed grid; loop over (batch, spatial) elements with tl.num_programs(0)
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for spatial in range(pid, total, num_progs):
        batch = spatial // (height * width)
        hw = spatial % (height * width)
        base = x_ptr + batch * num_channels * height * width + hw
        best_val = float('-inf')
        best_idx = 0
        for c in range(num_channels):
            val = tl.load(base + c * height * width)
            val = tl.minimum(tl.maximum(val, 0.0), threshold)
            if val > best_val:
                best_val = val
                best_idx = c
        tl.store(out_ptr + spatial, best_idx)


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
        total = batch_size * height * width
        out = torch.empty(batch_size, height, width, dtype=torch.int64, device=x.device)
        grid = (256,)
        _relu6_argmax_kernel[grid](
            x, out, self.num_channels, height, width, total, self.relu6_threshold,
        )
        return out
