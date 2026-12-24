import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    H, W, num_features,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one (batch, channel) instance.
    # Grid: (batch * num_features,)
    pid = tl.program_id(0)
    # pid indexes over batch * num_features
    # instance layout: x is (N, C, H, W)
    # pid = n * C + c
    c = pid % num_features
    # total elements in this instance
    hw = H * W
    # load the whole instance (H*W elements) in tiles
    base = pid * hw
    # compute mean and var over the instance
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < hw
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / hw
    var = total_sq / hw - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # normalize and store
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    for off in range(0, hw, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < hw
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        normed = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, normed, mask=mask)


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
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N * C,)
        _instance_norm_kernel[grid](
            x, self.weight, self.bias, out,
            H, W, C,
            self.eps,
            BLOCK_HW=1024,
        )
        return out
