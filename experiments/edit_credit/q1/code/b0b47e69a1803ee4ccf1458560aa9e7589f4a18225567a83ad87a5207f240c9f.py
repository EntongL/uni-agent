import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(x_ptr, out_ptr, in_features, height, width,
                               BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # x shape: (batch, in_features, height, width)
    # count_nonzero over dim=1 (in_features) after relu
    # For each (batch, height, width) position, count how many in_features
    # entries are > 0 after relu.
    base = x_ptr + row * in_features * height * width
    # row indexes over batch*height*width
    total = tl.zeros((), dtype=tl.int32)
    for f in range(0, in_features):
        # load the (height*width) slice for this feature
        offset = f * height * width
        # sum over the whole slice
        s = tl.zeros((), dtype=tl.int32)
        for i in range(0, height * width, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            mask = idx < height * width
            vals = tl.load(base + offset + idx, mask=mask, other=0.0)
            s += tl.sum(tl.where(vals > 0, 1, 0).to(tl.int32))
        total += s
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out_rows = batch * height * width
        out = torch.empty((batch, height, width), device=x.device, dtype=torch.int64)
        grid = (out_rows,)
        _relu_count_nonzero_kernel[grid](
            x, out, in_features, height, width, BLOCK=1024,
        )
        result = out + self.bias
        return result
