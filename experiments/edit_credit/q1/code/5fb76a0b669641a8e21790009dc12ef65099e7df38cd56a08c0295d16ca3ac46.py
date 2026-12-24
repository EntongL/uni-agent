import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(x_ptr, out_ptr, num_classes, hw,
                                 BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * num_classes * hw
    best_val = tl.full([1], -float('inf'), dtype=tl.float32)
    best_class = tl.zeros([1], dtype=tl.int32)
    for c in range(num_classes):
        # load this class's hw vector in tiles
        cmax = -float('inf')
        for h0 in range(0, hw, BLOCK_HW):
            offs = h0 + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            vals = tl.load(base + c * hw + offs, mask=mask,
                           other=-float('inf'))
            # tanh elementwise
            t = tl.math.tanh(vals)
            cmax = tl.maximum(cmax, tl.max(t))
        if cmax > best_val:
            best_val = cmax
            best_class = c
    # write one_hot row
    offs = tl.arange(0, num_classes)
    result = tl.where(offs == best_class, 1, 0)
    tl.store(out_ptr + batch * num_classes + offs, result)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_classes = self.num_classes
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch_size, num_classes), device=x.device,
                          dtype=torch.int64)
        _tanh_argmax_one_hot_kernel[(batch_size,)](
            x, out, num_classes, hw, BLOCK_HW=256)
        return out
