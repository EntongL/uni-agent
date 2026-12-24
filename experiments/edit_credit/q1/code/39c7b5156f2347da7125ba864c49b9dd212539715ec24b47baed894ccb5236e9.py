import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(x_ptr, out_ptr, in_features, height, width,
                               total_rows, BLOCK: tl.constexpr):
    # grid: (256, in_features); program_id(0) tiles over rows, program_id(1) is feature
    f = tl.program_id(1)
    r0 = tl.program_id(0)
    step = tl.num_programs(0)
    hw = height * width
    for r in range(r0, total_rows, step):
        base = x_ptr + r * in_features * hw + f * hw
        s = tl.zeros((), dtype=tl.int32)
        for i in range(0, hw, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            mask = idx < hw
            vals = tl.load(base + idx, mask=mask, other=0.0)
            s += tl.sum(tl.where(vals > 0, 1, 0).to(tl.int32))
        tl.atomic_add(out_ptr + r, s)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out_rows = batch * height * width
        out = torch.zeros((batch, height, width), device=x.device, dtype=torch.int32)
        grid = (256, in_features)
        _relu_count_nonzero_kernel[grid](
            x, out, in_features, height, width, out_rows, BLOCK=1024,
        )
        result = out.to(torch.int64) + self.bias
        return result
