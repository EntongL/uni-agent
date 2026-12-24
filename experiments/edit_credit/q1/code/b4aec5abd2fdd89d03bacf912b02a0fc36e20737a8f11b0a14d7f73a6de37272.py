import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr, num_classes, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    x_val = tl.load(x_ptr + pid)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes
    one_hot = ((cols == x_val) & mask).to(out_ptr.dtype.element_ty)
    out_ptrs = out_ptr + pid * num_classes + cols
    tl.store(out_ptrs, one_hot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        input_shape = self.input_shape
        num_classes = self.num_classes
        x_reshaped = torch.reshape(x, input_shape).contiguous()
        x_flat = x_reshaped.view(-1)
        N = x_flat.numel()
        out_shape = tuple(input_shape) + (num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        out_flat = out.view(N, num_classes)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _one_hot_kernel[(N,)](x_flat, out_flat, num_classes, BLOCK_SIZE=BLOCK_SIZE)
        return out
