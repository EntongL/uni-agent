import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) instance.
    # Instance size = height * width
    instance_id = tl.program_id(0)
    batch = instance_id // num_features
    channel = instance_id % num_features

    base = x_ptr + instance_id * height * width
    # Load the entire instance (height*width elements) in tiles
    total = height * width
    _acc_sum = tl.zeros((), dtype=tl.float32)
    _acc_sqsum = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        _acc_sum += tl.sum(vals)
        _acc_sqsum += tl.sum(vals * vals)

    mean = _acc_sum / total
    var = _acc_sqsum / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + channel)
    b = tl.load(bias_ptr + channel)

    out_base = out_ptr + instance_id * height * width
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        normed = (vals - mean) * rstd * w + b
        tl.store(out_base + idx, normed, mask=mask)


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
        batch_size, num_features, height, width = x.shape
        out = torch.empty_like(x)
        grid = (batch_size * num_features,)
        _instance_norm_kernel[grid](
            x, out, self.weight, self.bias,
            num_features, height, width, self.eps,
            BLOCK=1024,
        )
        return out
