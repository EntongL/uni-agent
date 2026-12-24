import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _one_hot_fused_kernel(x_ptr, out_ptr, num_classes, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one element of the flattened input
    pid = tl.program_id(0)
    # Load the input value (x is already contiguous flat)
    x_val = tl.load(x_ptr + pid)
    # Create one-hot vector
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_classes
    one_hot = ((cols == x_val) & mask).to(out_ptr.dtype.element_ty)
    # Store to output: output shape is input_shape + (num_classes,)
    # Since input is contiguous and reshape is a view, flat index pid maps directly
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
        # Make x contiguous and flatten - avoid torch.reshape by using .contiguous().view(-1)
        x_contig = x.contiguous()
        x_flat = x_contig.view(-1)
        N = x_flat.numel()
        # Output shape: input_shape + (num_classes,)
        out_shape = tuple(input_shape) + (num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        # Flatten output for kernel access - total elements = N * num_classes
        out_flat = out.view(-1)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _one_hot_fused_kernel[(N,)](x_flat, out_flat, num_classes, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
