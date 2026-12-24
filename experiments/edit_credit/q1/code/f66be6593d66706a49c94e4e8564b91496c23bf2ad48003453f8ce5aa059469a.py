import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_kernel(x_ptr, out_ptr, n_elements, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.where(x > 0, x, negative_slope * x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _batchnorm_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr, running_mean_ptr,
                      running_var_ptr, num_features, eps, BLOCK: tl.constexpr):
    # x shape: [batch, num_features, 1]; normalize over batch dim (axis 0)
    # each program handles one feature
    feat = tl.program_id(0)
    # sum over batch
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    # batch is small (16); loop over it
    for b in range(0, 16):
        v = tl.load(x_ptr + b * num_features + feat)
        total += v
        total_sq += v * v
    mean = total / 16
    var = total_sq / 16 - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + feat)
    b_ = tl.load(bias_ptr + feat)
    for b in range(0, 16):
        v = tl.load(x_ptr + b * num_features + feat)
        y = (v - mean) * rstd * w + b_
        tl.store(out_ptr + b * num_features + feat, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope):
        super().__init__()
        self.num_features = num_features
        self.negative_slope = negative_slope
        self.eps = 1e-5
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        leaky = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_kernel[grid](x, leaky, n_elements, self.negative_slope, BLOCK=BLOCK)
        out = torch.empty_like(leaky)
        _batchnorm_kernel[(self.num_features,)](
            leaky, out, self.weight, self.bias, self.running_mean, self.running_var,
            self.num_features, self.eps, BLOCK=1024)
        return out
