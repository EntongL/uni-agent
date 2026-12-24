import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mean_kernel(x_ptr, out_ptr, batch, in_features, height, width,
                       BLOCK: tl.constexpr):
    # Each program handles one (h, w) output position across the batch.
    pid = tl.program_id(0)
    hw = height * width
    h = pid // width
    w = pid % width
    # out layout: [batch, 1, height, width]
    for b in range(batch):
        total = tl.zeros((1,), dtype=tl.float32)
        for f in range(in_features):
            ptr = x_ptr + ((b * in_features + f) * height + h) * width + w
            v = tl.load(ptr)
            v = tl.maximum(v, 0.0)
            total += tl.full((1,), v, dtype=tl.float32)
        result = tl.sum(total) / in_features
        tl.store(out_ptr + (b * hw) + (h * width) + w, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=torch.float32, device=x.device)
        grid = (height * width,)
        _relu_mean_kernel[grid](
            x, out, batch, in_features, height, width, BLOCK=32,
        )
        return out
