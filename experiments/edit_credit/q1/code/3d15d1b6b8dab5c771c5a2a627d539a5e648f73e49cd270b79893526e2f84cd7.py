import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_or_kernel(x_ptr, y_ptr, out_ptr, num_classes, length):
    # out shape: (batch, length, num_classes)
    # out[b, t, c] = 1 if x[b,t] == c or y[b,t] == c
    bt = tl.program_id(0)
    xv = tl.load(x_ptr + bt)
    yv = tl.load(y_ptr + bt)
    for c in range(0, num_classes):
        val = (xv == c) | (yv == c)
        tl.store(out_ptr + bt * num_classes + c,
                 val.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_classes, maxlen):
        super().__init__()
        self.maxlen = maxlen
        self.num_classes = num_classes

    def forward(self, x, y):
        batch_size = x.shape[0]
        length = x.shape[1]
        out = torch.empty((batch_size, length, self.num_classes),
                          dtype=torch.bool, device=x.device)
        grid = (batch_size * length,)
        _one_hot_or_kernel[grid](x, y, out, self.num_classes, length)
        return out
