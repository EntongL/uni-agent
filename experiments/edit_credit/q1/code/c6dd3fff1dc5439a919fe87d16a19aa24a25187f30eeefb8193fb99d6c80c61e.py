import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(
    x_ptr,          # input float32, shape (B, C, HW)
    out_ptr,        # output int64, shape (B, HW, C)
    HW,
    C: tl.constexpr,
):
    pid = tl.program_id(0)          # linear index over B*HW
    hw = pid % HW
    b = pid // HW

    # Load all C channel values for this (b, hw) element, apply tanh.
    c_idx = tl.arange(0, C)
    # input offset: b*C*HW + c*HW + hw
    x_off = b * C * HW + c_idx * HW + hw
    vals = tl.load(x_ptr + x_off).to(tl.float32)
    vals = tl.math.tanh(vals)

    mx = tl.max(vals, 0)
    eq = vals == mx
    # argmax == index of the first (lowest) True entry
    onehot = tl.where(eq, 1, 0).to(tl.int64)
    argmax = tl.sum(onehot * c_idx, 0)

    # Write one-hot row of length C at out[b, hw, :]
    oc_idx = tl.arange(0, C)
    out_off = (b * HW + hw) * C + oc_idx
    row = (oc_idx == argmax).to(tl.int64)
    tl.store(out_ptr + out_off, row)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, HW, C), dtype=torch.int64, device=x.device)
        grid = (B * HW,)
        _tanh_one_hot_kernel[grid](x, out, HW, C)
        return out
