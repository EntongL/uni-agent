import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(
    x_ptr, out_ptr,
    height, width,
    threshold1, threshold2,
):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    h = hw // width
    w = hw % width
    feat = tl.arange(0, 16)
    vals = tl.load(x_ptr + (b * 10 + feat) * height * width + h * width + w)
    vals = vals - tl.max(vals, 0)
    exp = tl.exp(vals)
    exp = exp / tl.sum(exp, 0)
    result = (exp > threshold1) | (exp > threshold2)
    tl.store(out_ptr + (b * 10 + feat) * height * width + h * width + w, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, feat, height, width = x.shape
        grid = (batch, height * width)
        _softmax_or_kernel[grid](x, out, height, width, self.threshold1, self.threshold2)
        return out
