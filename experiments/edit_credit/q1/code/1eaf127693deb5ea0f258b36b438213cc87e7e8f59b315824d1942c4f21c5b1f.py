import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_relu6_kernel(X, Indices, Out, INPUT_SIZE, NUM_CLASSES, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < NUM_CLASSES
    idx = tl.load(Indices + row * NUM_CLASSES + cols, mask=mask, other=0).to(tl.int32)
    vals = tl.load(X + row * INPUT_SIZE + idx, mask=mask, other=0)
    vals = tl.minimum(tl.maximum(vals, 0), 6)
    tl.store(Out + row * NUM_CLASSES + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x, indices):
        out = torch.empty(x.shape[0], self.num_classes, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(self.num_classes)
        _gather_relu6_kernel[(x.shape[0],)](x, indices, out, self.input_size, self.num_classes, BLOCK=BLOCK)
        return out
