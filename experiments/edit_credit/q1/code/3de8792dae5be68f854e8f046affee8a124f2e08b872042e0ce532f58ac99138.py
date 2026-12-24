import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_onehot_kernel(x_ptr, out_ptr, num_classes, HW,
                         BLOCK_HW: tl.constexpr):
    batch_id = tl.program_id(0)
    x_base = x_ptr + batch_id * num_classes * HW
    out_base = out_ptr + batch_id * HW * num_classes
    for hwi in range(0, HW, BLOCK_HW):
        offs = hwi + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        vals = tl.load(x_base + tl.arange(0, num_classes) * HW + offs,
                       mask=mask[None, :], other=-float('inf'))
        vals = tl.math.tanh(vals)
        max_val = tl.max(vals, axis=0)
        max_idx = tl.argmax(vals, axis=0)
        result = (max_val == max_idx.to(x_ptr.dtype.element_ty))
        out_ptrs = out_base + offs[:, None] * num_classes + tl.arange(0, num_classes)[None, :]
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
        _tanh_onehot_kernel[grid](x, out, nc, HW, BLOCK_HW=BLOCK_HW)
        return out
