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
def _batchnorm_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                      num_features, batch, eps, BLOCK: tl.constexpr):
    # train-mode BatchNorm1d: normalize over batch dim using batch stats
    # each program handles one feature, loads the whole batch column as a block
    feat = tl.program_id(0)
    b_offs = tl.arange(0, BLOCK)
    b_mask = b_offs < batch
    col = tl.load(x_ptr + b_offs * num_features + feat, mask=b_mask, other=0.0)
    # zero out masked lanes so they do not pollute the variance sum
    col = tl.where(b_mask, col, 0.0)
    mean = tl.sum(col) / batch
    centered = tl.where(b_mask, col - mean, 0.0)
    var = tl.sum(centered * centered) / batch
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + feat)
    b_ = tl.load(bias_ptr + feat)
    y = centered * rstd * w + b_
    tl.store(out_ptr + b_offs * num_features + feat, y, mask=b_mask)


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
        batch = x.shape[0]
        _batchnorm_kernel[(self.num_features,)](
            leaky, out, self.weight, self.bias,
            self.num_features, batch, self.eps, BLOCK=32)
        return out
