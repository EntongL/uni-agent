import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, Out,
                    num_classes,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Load the scalar value (int32)
    x_val = tl.load(X + pid)
    # Create one-hot vector
    offsets = tl.arange(0, BLOCK_SIZE)
    # Mask for valid classes
    mask = offsets < num_classes
    # One-hot: 1 where offset == x_val, 0 elsewhere; cast to int64
    one_hot = (offsets == x_val).to(tl.int64)
    # Store with mask
    tl.store(Out + pid * num_classes + offsets, one_hot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        x_reshaped = torch.reshape(x, self.input_shape)
        num_elements = x_reshaped.numel()
        # Output shape: input_shape + (num_classes,)
        out_shape = tuple(self.input_shape) + (self.num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        # BLOCK_SIZE must be a power of 2 and >= num_classes
        BLOCK_SIZE = triton.next_power_of_2(self.num_classes)

        _one_hot_kernel[(num_elements,)](
            x_reshaped, out,
            self.num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
