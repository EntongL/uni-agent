import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(
    x_ptr, out_ptr,
    num_classes: tl.constexpr, height, width,
):
    pid = tl.program_id(0)
    total_hw = height * width
    batch_idx = pid // total_hw
    hw_idx = pid % total_hw
    h_idx = hw_idx // width
    w_idx = hw_idx % width

    offs = tl.arange(0, num_classes)
    vals = tl.load(x_ptr + (batch_idx * num_classes + offs) * height * width + h_idx * width + w_idx)
    tvals = tl.math.tanh(vals)
    amax = tl.max(tvals, axis=0)
    idx_max = tl.argmax(tvals, axis=0)
    result = (offs == idx_max).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + ((batch_idx * height + h_idx) * width + w_idx) * num_classes + offs, result)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size, nc, height, width = x.shape
        out = torch.empty(batch_size, height, width, nc, device=x.device, dtype=torch.float32)
        grid = (batch_size * height * width,)
        _tanh_one_hot_kernel[grid](x, out, nc, height, width)
        return out
