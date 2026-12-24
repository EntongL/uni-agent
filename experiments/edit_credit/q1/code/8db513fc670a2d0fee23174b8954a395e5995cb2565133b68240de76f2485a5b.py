import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_one_hot_kernel(x_ptr, out_ptr, num_classes, height, width,
                        BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    # x layout: [batch, num_classes, height, width]
    base = batch * num_classes * height * width
    total = height * width
    for idx in range(0, total, BLOCK):
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < total
        # argmax over classes of erf(x) == argmax over classes of x (erf monotonic)
        best_val = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        best_idx = tl.zeros([BLOCK], dtype=tl.int32)
        for c in range(0, num_classes):
            vals = tl.load(x_ptr + base + c * height * width + offs,
                           mask=mask, other=float('-inf'))
            better = vals > best_val
            best_val = tl.where(better, vals, best_val)
            best_idx = tl.where(better, c, best_idx)
        # out layout: [batch, height, width, num_classes]
        # out offset for (batch, pos, c) = batch*total + pos*num_classes + c
        out_base = batch * total
        for c in range(0, num_classes):
            is_match = (best_idx == c) & mask
            tl.store(out_ptr + out_base + offs * num_classes + c,
                     tl.where(is_match, 1, 0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch, num_classes, height, width = x.shape
        out = torch.empty((batch, height, width, num_classes),
                          dtype=torch.int64, device=x.device)
        BLOCK = 256
        grid = (batch,)
        _erf_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK=BLOCK,
        )
        return out
