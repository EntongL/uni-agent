import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_or_kernel(x_ptr, y_ptr, out_ptr, num_classes, length,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row (batch element)
    row = pid
    x_row = tl.load(x_ptr + row * length)
    y_row = tl.load(y_ptr + row * length)
    # output shape: (batch, num_classes)
    # out[row, c] = 1 if x_row == c or y_row == c
    for c in range(0, num_classes):
        val = (x_row == c) | (y_row == c)
        tl.store(out_ptr + row * num_classes + c, val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_classes, maxlen):
        super().__init__()
        self.maxlen = maxlen
        self.num_classes = num_classes

    def forward(self, x, y):
        batch_size = x.shape[0]
        length = x.shape[1]
        out = torch.empty((batch_size, self.num_classes),
                          dtype=torch.bool, device=x.device)
        grid = (batch_size,)
        _one_hot_or_kernel[grid](x, y, out, self.num_classes, length,
                                 BLOCK=1)
        return out
