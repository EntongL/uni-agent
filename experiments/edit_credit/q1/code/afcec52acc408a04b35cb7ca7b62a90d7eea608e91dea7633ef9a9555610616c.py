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
    # find argmax over num_classes for each (h, w)
    # We process one (h, w) per program iteration via loop over spatial dims.
    # Simpler: each program handles one batch, loops over all spatial positions.
    total = height * width
    for idx in range(0, total, BLOCK):
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < total
        # for each spatial position, load the num_classes values
        # x[batch, c, h, w] -> offset = base + c*height*width + pos
        # We need argmax over c. Load a [BLOCK, num_classes] tile.
        c = tl.arange(0, BLOCK)  # reuse BLOCK as class block (num_classes small)
        # Actually num_classes is small (10). Load [BLOCK spatial, num_classes]
        # Use a 2D load: spatial axis x class axis
        # We'll do it with a loop over classes to keep it simple.
        best_val = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        best_idx = tl.zeros([BLOCK], dtype=tl.int32)
        for c in range(0, num_classes):
            vals = tl.load(x_ptr + base + c * height * width + offs,
                           mask=mask, other=float('-inf'))
            vals = tl.math.erf(vals)
            better = vals > best_val
            best_val = tl.where(better, vals, best_val)
            best_idx = tl.where(better, c, best_idx)
        # write one_hot: out[batch, class, h, w]
        # out offset for (batch, best_idx, pos) = batch*num_classes*hw + best_idx*hw + pos
        out_base = batch * num_classes * height * width
        for c in range(0, num_classes):
            is_match = (best_idx == c) & mask
            tl.store(out_ptr + out_base + c * height * width + offs,
                     tl.where(is_match, 1, 0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch, num_classes, height, width = x.shape
        out = torch.empty((batch, num_classes, height, width),
                          dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (batch,)
        _erf_one_hot_kernel[grid](
            x, out, num_classes, height, width,
            BLOCK=BLOCK,
        )
        return out
