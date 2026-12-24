import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(x_ptr, out_ptr, height, width, num_classes):
    b = tl.program_id(0)
    hw = height * width
    # load the b row: [num_classes, hw]
    # process in tiles over hw
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    # iterate over classes, and for each class compute max over hw
    for c in range(num_classes):
        # compute max of x[b, c, :] after tanh
        # tanh is monotonic, so argmax of tanh == argmax of x
        cmax = tl.full([1], float('-inf'), dtype=tl.float32)
        for h in range(0, hw, 256):
            offs = h + tl.arange(0, 256)
            mask = offs < hw
            vals = tl.load(x_ptr + (b * num_classes + c) * hw + offs, mask=mask, other=float('-inf'))
            cmax = tl.maximum(cmax, tl.max(vals))
        if cmax > best_val:
            best_val = cmax
            best_idx = c
    # write one_hot
    for c in range(num_classes):
        val = tl.where(c == best_idx, 1, 0)
        tl.store(out_ptr + b * num_classes + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.zeros(x.shape[0], self.num_classes, device=x.device, dtype=torch.int64)
        _tanh_one_hot_kernel[(x.shape[0],)](x, out, x.shape[2], x.shape[3], self.num_classes)
        return out
