import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, height, width, num_classes, TILE_HW: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * num_classes * height * width
    total = num_classes * height * width
    best_val = -float('inf')
    best_idx = 0
    for start in range(0, total, TILE_HW):
        offs = start + tl.arange(0, TILE_HW)
        mask = offs < total
        vals = tl.load(base + offs, mask=mask, other=-float('inf'))
        vals = tl.math.tanh(vals)
        cur_max = tl.max(vals)
        if cur_max > best_val:
            best_val = cur_max
            local_idx = tl.argmax(vals, axis=0)
            best_idx = start + local_idx
    class_idx = best_idx // (height * width)
    out_base = out_ptr + batch * num_classes
    for c in range(0, num_classes):
        val = tl.where(c == class_idx, 1, 0)
        tl.store(out_base + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.zeros(batch_size, self.num_classes, device=x.device, dtype=torch.int64)
        TILE_HW = 1024
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, height, width, self.num_classes,
            TILE_HW=TILE_HW,
        )
        return out
