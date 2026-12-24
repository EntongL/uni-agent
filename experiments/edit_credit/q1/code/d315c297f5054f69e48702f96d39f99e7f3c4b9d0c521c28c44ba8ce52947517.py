import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(x_ptr, out_ptr, in_features, height, width,
                               total_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    step = tl.num_programs(0)
    for r in range(row, total_rows, step):
        base = x_ptr + r * in_features * height * width
        total = tl.zeros((), dtype=tl.int32)
        for f in range(0, in_features):
            offset = f * height * width
            s = tl.zeros((), dtype=tl.int32)
            for i in range(0, height * width, BLOCK):
                idx = i + tl.arange(0, BLOCK)
                mask = idx < height * width
                vals = tl.load(base + offset + idx, mask=mask, other=0.0)
                s += tl.sum(tl.where(vals > 0, 1, 0).to(tl.int32))
            total += s
        tl.store(out_ptr + r, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out_rows = batch * height * width
        out = torch.empty((batch, height, width), device=x.device, dtype=torch.int64)
        grid = (256,)
        _relu_count_nonzero_kernel[grid](
            x, out, in_features, height, width, out_rows, BLOCK=1024,
        )
        result = out + self.bias
        return result
