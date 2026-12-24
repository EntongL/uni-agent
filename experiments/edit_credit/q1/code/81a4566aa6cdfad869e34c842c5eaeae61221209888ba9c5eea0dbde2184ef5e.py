import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, num_classes, hw, BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, spatial) position across all classes.
    # x shape: (batch, num_classes, height, width); softmax over dim=1.
    b = tl.program_id(0)
    s = tl.program_id(1)
    # pointer to x[b, :, s]
    base = x_ptr + (b * num_classes + s) * 0  # placeholder
    # x is contiguous (batch, num_classes, hw); element (b, c, s) at b*num_classes*hw + c*hw + s
    ptr = x_ptr + b * num_classes * hw + s
    offs = tl.arange(0, BLOCK_HW)
    # load all classes for this spatial position: stride hw
    vals = tl.load(ptr + offs * hw, mask=offs < num_classes, other=float('-inf'))
    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    denom = tl.sum(exp, axis=0)
    result = exp / denom
    result = tl.minimum(tl.maximum(result, -1.0), 1.0)
    out_ptr + b * num_classes * hw + s
    tl.store(out_ptr + b * num_classes * hw + s + offs * hw, result, mask=offs < num_classes)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, num_classes, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        BLOCK_HW = 16
        grid = (batch, hw)
        _softmax_hardtanh_kernel[grid](
            x, out, num_classes, hw, BLOCK_HW=BLOCK_HW,
        )
        return out
