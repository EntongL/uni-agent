import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(X, Out, num_classes, height, width,
                                 HW: tl.constexpr):
    b = tl.program_id(0)
    # load the whole (num_classes, HW) slice for this batch element
    # num_classes is small (10); HW = 28*28 = 784
    # load as 2D: [num_classes, HW]
    cls_idx = tl.arange(0, 16)  # pad to 16
    hw_idx = tl.arange(0, HW)
    # X layout: [batch, num_classes, height, width] -> contiguous [batch, num_classes, HW]
    x_ptr = X + b * num_classes * HW
    mask_cls = cls_idx < num_classes
    # load [16, HW]
    x = tl.load(x_ptr + cls_idx[:, None] * HW + hw_idx[None, :],
                mask=mask_cls[:, None], other=0.0)
    # tanh
    x = tl.math.tanh(x)
    # argmax over num_classes dim (dim 0 of x), for each hw position
    # we want for each hw: which class has max tanh value
    # max over cls axis
    max_val = tl.max(x, axis=0)  # [HW]
    # argmax: find first cls index where x == max_val
    # compute for each cls whether it is the argmax
    is_max = (x == max_val[None, :]) & mask_cls  # [16, HW]
    # argmax = sum of cls_idx * is_max (since only one should be true, or first)
    # to get first: use min of cls_idx where is_max
    # simpler: argmax_idx = sum(cls_idx * is_max) won't work if multiple
    # use: argmax = min(cls_idx where is_max, else large)
    argmax_idx = tl.min(tl.where(is_max, cls_idx, 16), axis=0)  # [HW]

    # now write one_hot: Out[b, class, h, w] = 1 if class == argmax_idx[h,w]
    # Out layout: [batch, num_classes, height, width]
    out_ptr = Out + b * num_classes * HW
    # for each cls in [0, num_classes), set Out[cls, hw] = 1 if cls == argmax_idx[hw]
    out_mask = (cls_idx[:, None] == argmax_idx[None, :])  # [16, HW]
    tl.store(out_ptr + cls_idx[:, None] * HW + hw_idx[None, :],
             tl.where(out_mask, 1, 0),
             mask=mask_cls[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        height, width = x.shape[2], x.shape[3]
        HW = height * width
        out = torch.empty((batch_size, num_classes, height, width),
                          dtype=x.dtype, device=x.device)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width, HW=HW,
        )
        return out
