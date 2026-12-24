import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_min_kernel(x_ptr, out_ptr, scale_ptr, n_features, eps,
                   BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_features
    x_row = tl.load(x_ptr + row_idx * n_features + offs, mask=mask, other=0.0)
    scale_val = tl.load(scale_ptr)
    x_row = tl.minimum(x_row, scale_val)
    mean = tl.sum(x_row, axis=0) / n_features
    centered = x_row - mean
    var = tl.sum(centered * centered, axis=0) / n_features
    rstd = 1.0 / tl.sqrt(var + eps)
    y = centered * rstd
    tl.store(out_ptr + row_idx * n_features + offs, y, mask=mask)


@triton.jit
def _ln_min_kernel_affine(x_ptr, weight_ptr, bias_ptr, out_ptr, scale_ptr,
                          n_features, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_features
    x_row = tl.load(x_ptr + row_idx * n_features + offs, mask=mask, other=0.0)
    scale_val = tl.load(scale_ptr)
    x_row = tl.minimum(x_row, scale_val)
    mean = tl.sum(x_row, axis=0) / n_features
    centered = x_row - mean
    var = tl.sum(centered * centered, axis=0) / n_features
    rstd = 1.0 / tl.sqrt(var + eps)
    weight = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = centered * rstd * weight + bias
    tl.store(out_ptr + row_idx * n_features + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.scale = nn.Parameter(torch.tensor([2.0]))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_features = self.num_features
        block_size = triton.next_power_of_2(n_features)
        grid = (x.shape[0],)
        if self.elementwise_affine:
            _ln_min_kernel_affine[grid](
                x, self.weight, self.bias, out, self.scale,
                n_features, self.eps, BLOCK_SIZE=block_size,
            )
        else:
            _ln_min_kernel[grid](
                x, out, self.scale,
                n_features, self.eps, BLOCK_SIZE=block_size,
            )
        return out
