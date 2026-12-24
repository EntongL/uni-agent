import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(x_ptr, out_ptr, w_ptr, b_ptr,
                          height, width, num_features, eps,
                          BLOCK_HW: tl.constexpr):
    # Each program handles one (batch, channel) instance.
    # Instance layout: x[b, c, h, w] contiguous over h*w.
    instance_id = tl.program_id(0)
    c = instance_id % num_features
    base = instance_id * height * width

    # Load the whole instance (height*width elements) in tiles.
    hw = height * width
    # Compute mean and variance over the instance.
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
    rstd = tl.math.rsqrt(var + eps)

    # Normalize and apply affine.
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    for off in range(0, hw, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < hw
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_features = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        grid = (batch_size * num_features,)
        _instance_norm_kernel[grid](
            x, out, self.weight, self.bias,
            height, width, num_features, self.eps,
            BLOCK_HW=1024,
        )
        return out
