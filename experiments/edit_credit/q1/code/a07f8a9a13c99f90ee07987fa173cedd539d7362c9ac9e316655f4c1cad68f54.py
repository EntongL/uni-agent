import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(X, Out, num_classes, height, width,
                                 HW: tl.constexpr):
    b = tl.program_id(0)
    cls_idx = tl.arange(0, 16)  # pad to 16
    hw_idx = tl.arange(0, HW)
    # X layout: [batch, num_classes, height, width] -> contiguous [batch, num_classes, HW]
    x_ptr = X + b * num_classes * HW
    mask_cls = cls_idx < num_classes
    # load [16, HW]
    x = tl.load(x_ptr + cls_idx[:, None] * HW + hw_idx[None, :],
                mask=mask_cls[:, None], other=float('-inf'))
    # tanh
    x = tl.math.tanh(x)
    # argmax over num_classes dim (dim 0 of x), for each hw position
    max_val = tl.max(x, axis=0)  # [HW]
    # find first cls index where x == max_val (PyTorch argmax returns first)
    is_max = (x == max_val[None, :]) & mask_cls[:, None]  # [16, HW]
    argmax_idx = tl.min(tl.where(is_max, cls_idx[:, None], 16), axis=0)  # [HW]

    # Output layout: F.one_hot returns [batch, height, width, num_classes]
    # Out[b, hw, cls] = 1 if cls == argmax_idx[hw]
    out_ptr = Out + b * HW * num_classes
    # for each hw and cls: Out[hw, cls] = 1 if cls == argmax_idx[hw]
    out_mask = (cls_idx[None, :] == argmax_idx[:, None])  # [HW, 16]
    tl.store(out_ptr + hw_idx[:, None] * num_classes + cls_idx[None, :],
             tl.where(out_mask, 1, 0),
             mask=mask_cls[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        batch_size = x.shape[0]
        num_classes = self.num_classes
        height, width = x.shape[2], x.shape[3]
        HW = height * width
        # F.one_hot(argmax(dim=1), num_classes) on [B, C, H, W] gives [B, H, W, C]
        out = torch.empty((batch_size, height, width, num_classes),
                          dtype=x.dtype, device=x.device)
        grid = (batch_size,)
        _tanh_argmax_one_hot_kernel[grid](
            x, out, num_classes, height, width, HW=HW,
        )
        return out
