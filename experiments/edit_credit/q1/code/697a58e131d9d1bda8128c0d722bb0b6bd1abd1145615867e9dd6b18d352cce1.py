import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr, mean_ptr,
                          channels, height, width,
                          BLOCK: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * channels * height * width
    total = tl.zeros((), dtype=tl.float32)
    for c in range(0, channels):
        cbase = base + c * height * width
        for off in range(0, height * width, BLOCK):
            vals = tl.load(cbase + off + tl.arange(0, BLOCK),
                           mask=(off + tl.arange(0, BLOCK) < height * width),
                           other=0.0)
            total += tl.sum(vals)
    result = total / (channels * height * width)
    result = result + tl.load(mean_ptr)
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch,), dtype=torch.float32, device=x.device)
        grid = (batch,)
        _flatten_mean_kernel[grid](
            x, out, self.mean,
            channels, height, width,
            BLOCK=1024,
        )
        return out
