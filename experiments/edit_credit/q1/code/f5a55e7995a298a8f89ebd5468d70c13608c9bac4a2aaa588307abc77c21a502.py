import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(
    x_ptr, out_ptr,
    height, width,
    threshold1, threshold2,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    # loop over width in blocks
    for w0 in range(0, width, BLOCK_W):
        w = w0 + tl.arange(0, BLOCK_W)
        mask = w < width
        feat = tl.arange(0, 16)
        # load [16, BLOCK_W] block: x[b, feat, h, w]
        vals = tl.load(x_ptr + (b * 10 + feat)[:, None] * height * width + h * width + w[None, :], mask=mask[None, :], other=float('-inf'))
        vals = vals - tl.max(vals, 0, keep_dims=True)
        exp = tl.exp(vals)
        exp = exp / tl.sum(exp, 0, keep_dims=True)
        result = (exp > threshold1) | (exp > threshold2)
        tl.store(out_ptr + (b * 10 + feat)[:, None] * height * width + h * width + w[None, :], result, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, feat, height, width = x.shape
        grid = (batch, height)
        _softmax_or_kernel[grid](x, out, height, width, self.threshold1, self.threshold2, BLOCK_W=64)
        return out
