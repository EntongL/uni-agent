import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_remainder_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                          channels, groups, spatial,
                          eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = channels * spatial
    ch = pid * channels
    # group id for this sample's channel block
    g = ch // groups
    # load the whole group: channels_in_group * spatial elements
    # group channel range: [g*groups, (g+1)*groups)
    gch_start = g * groups
    gch_end = (g + 1) * groups
    # compute mean and var over the group
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for c in range(gch_start, gch_end):
        offs = tl.arange(0, BLOCK)
        mask = offs < spatial
        vals = tl.load(x_ptr + (pid * channels + c) * spatial + offs,
                       mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    group_size = groups * spatial
    mean = total / group_size
    var = total_sq / group_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # normalize and store for this sample's channels
    for c in range(ch, ch + channels):
        offs = tl.arange(0, BLOCK)
        mask = offs < spatial
        vals = tl.load(x_ptr + (pid * channels + c) * spatial + offs,
                       mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        # torch.remainder(y, 2.0)
        y = y - 2.0 * tl.floor(y / 2.0)
        tl.store(out_ptr + (pid * channels + c) * spatial + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.weight = torch.ones(num_channels)
        self.bias = torch.zeros(num_channels)
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = self.num_channels
        spatial = x.shape[2] * x.shape[3]
        # flatten spatial dims view
        x_flat = x.reshape(batch, channels, spatial)
        out_flat = out.reshape(batch, channels, spatial)
        BLOCK = 128
        grid = (batch,)
        _gn_remainder_kernel[grid](
            x_flat, self.weight, self.bias, out_flat,
            channels, self.num_groups, spatial,
            self.eps, BLOCK=BLOCK,
        )
        return out
