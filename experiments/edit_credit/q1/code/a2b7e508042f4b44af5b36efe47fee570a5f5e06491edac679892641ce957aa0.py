import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    num_h, num_w, eps,
    BLOCK: tl.constexpr,
):
    # each program handles one (batch, channel) instance
    idx = tl.program_id(0)
    n_w = num_w
    # pointer to start of this instance's HxW plane
    base = x_ptr + idx * num_h * n_w
    # compute mean and var over the whole plane
    total = num_h * n_w
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < total
        vals = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        acc_sum += vals
        acc_sq += vals * vals
    mean = tl.sum(acc_sum) / total
    var = tl.sum(acc_sq) / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize and write
    for off in range(0, total, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < total
        vals = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        # channel index for weight/bias
        ch = idx // num_h
        w = tl.load(w_ptr + ch)
        b = tl.load(b_ptr + ch)
        y = (vals - mean) * rstd * w + b
        tl.store(out_ptr + idx * num_h * n_w + cols, y, mask=mask)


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
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        grid = (b * c,)
        _instance_norm_kernel[grid](
            x, self.weight, self.bias, out,
            h, w, self.eps,
            BLOCK=1024,
        )
        return out
