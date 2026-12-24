import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, out_ptr,
    IF: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    base = x_ptr + batch * IF * H * W
    total_elems = IF * H * W
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, total_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(base + idx).to(tl.float32)
        acc += libdevice.tanh(vals)
    total = tl.sum(acc)
    # Store total into all H*W positions for this batch
    out_base = out_ptr + batch * H * W
    for h in range(0, H):
        for w in range(0, W):
            tl.store(out_base + h * W + w, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(tuple(bias_shape)))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1, self.height, self.width), device=x.device, dtype=torch.float32)
        grid = (batch_size,)
        _tanh_sum_bias_kernel[grid](
            x, out,
            IF=self.in_features, H=self.height, W=self.width,
            BLOCK=1024,
        )
        out += self.bias
        return out
