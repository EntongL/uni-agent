import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    height, width, eps,
    HW,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) instance.
    # x layout: (N, C, H, W) contiguous. instance for (n, c) is at
    # offset (n * C + c) * HW, length HW.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * tl.num_programs(1) + c) * HW

    # Load the whole instance in tiles to compute mean and var.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / HW
    var = total_sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and apply affine.
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        out = torch.empty_like(x)
        HW = h * w
        BLOCK = 1024
        grid = (n, c)
        _instance_norm_kernel[grid](
            x, out, self.weight, self.bias,
            h, w, self.eps,
            HW,
            BLOCK=BLOCK,
        )
        return out
