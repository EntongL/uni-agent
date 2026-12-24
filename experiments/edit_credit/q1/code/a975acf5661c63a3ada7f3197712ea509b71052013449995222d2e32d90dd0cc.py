import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_onehot_kernel(x_ptr, out_ptr, HW,
                        NUM_CLASSES: tl.constexpr, BLOCK_HW: tl.constexpr):
    batch_id = tl.program_id(0)
    x_base = x_ptr + batch_id * NUM_CLASSES * HW
    out_base = out_ptr + batch_id * HW * NUM_CLASSES
    for hwi in range(0, HW, BLOCK_HW):
        offs = hwi + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        vals = tl.load(x_base + tl.arange(0, NUM_CLASSES)[:, None] * HW + offs[None, :],
                       mask=mask[None, :], other=-float('inf'))
        vals = tl.math.tanh(vals)
        max_val = tl.max(vals, axis=0)
        max_idx = tl.argmax(vals, axis=0)
        result = (max_val == max_idx.to(vals.dtype))
        out_ptrs = out_base + offs[:, None] * NUM_CLASSES + tl.arange(0, NUM_CLASSES)[None, :]
        tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty), mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size, nc, h, w = x.shape
        out = torch.empty(batch_size, h, w, nc, device=x.device, dtype=torch.int64)
        HW = h * w
        BLOCK_HW = 64
        grid = (batch_size,)
        _tanh_onehot_kernel[grid](x, out, HW, NUM_CLASSES=nc, BLOCK_HW=BLOCK_HW)
        return out
