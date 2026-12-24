import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm1d_kernel(
    x_ptr, weight_ptr, bias_ptr, run_mean_ptr, run_var_ptr, out_ptr,
    batch_size, num_features, eps,
    TRAINING: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    rmask = rows < batch_size
    x = tl.load(x_ptr + rows * num_features + col, mask=rmask, other=0.0)
    w = tl.load(weight_ptr + col)
    b = tl.load(bias_ptr + col)
    if TRAINING:
        mean = tl.sum(x) / batch_size
        diff = tl.where(rmask, x - mean, 0.0)
        var = tl.sum(diff * diff) / batch_size
        rstd = tl.math.rsqrt(var + eps)
        y = (x - mean) * rstd * w + b
    else:
        rm = tl.load(run_mean_ptr + col)
        rv = tl.load(run_var_ptr + col)
        rstd = tl.math.rsqrt(rv + eps)
        y = (x - rm) * rstd * w + b
    tl.store(out_ptr + rows * num_features + col, y, mask=rmask)


@triton.jit
def _rowmin_kernel(
    x_ptr, out_ptr,
    num_features,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=float('inf'))
    m = tl.min(x)
    tl.store(out_ptr + row, m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        batch_size, num_features = x.shape
        x_min = torch.empty(batch_size, 1, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        BLOCK_N = 128
        _rowmin_kernel[(batch_size,)](x, x_min, num_features, BLOCK_N=32)
        _batchnorm1d_kernel[(num_features,)](
            x, self.weight, self.bias, self.running_mean, self.running_var, out,
            batch_size, num_features, self.eps,
            TRAINING=self.training,
            BLOCK_N=BLOCK_N,
        )
        return x_min, out
