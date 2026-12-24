import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, Out, num_classes, hw, BLOCK_HW: tl.constexpr):
    batch = tl.program_id(0)
    x_base = X + batch * num_classes * hw
    # tanh is monotonic, so argmax of tanh(x) == argmax of x
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_cls = tl.zeros([1], dtype=tl.int32)
    for c in range(num_classes):
        cmax = tl.full([1], float('-inf'), dtype=tl.float32)
        for h0 in range(0, hw, BLOCK_HW):
            offs = h0 + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            v = tl.load(x_base + c * hw + offs, mask=mask, other=float('-inf'))
            cmax = tl.maximum(cmax, tl.max(v))
        new_val = tl.where(cmax > best_val, cmax, best_val)
        new_cls = tl.where(cmax > best_val, tl.full([1], c, dtype=tl.int32), best_cls)
        best_val = new_val
        best_cls = new_cls
    best_cls_scalar = tl.max(best_cls)
    out_base = Out + batch * num_classes
    for c in range(num_classes):
        val = tl.where(c == best_cls_scalar, 1, 0)
        tl.store(out_base + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_classes = self.num_classes
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch_size, num_classes), device=x.device, dtype=torch.int64)
        _tanh_one_hot_kernel[(batch_size,)](
            x, out, num_classes, hw, BLOCK_HW=128,
        )
        return out
