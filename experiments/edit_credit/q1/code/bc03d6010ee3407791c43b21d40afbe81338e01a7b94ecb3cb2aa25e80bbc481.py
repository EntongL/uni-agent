import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, sum_ptr, sqsum_ptr, hw, eps,
                     BLOCK_HW: tl.constexpr):
    f = tl.program_id(0)
    base = f * hw
    total = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        vals = tl.load(x_ptr + base + idx).to(tl.float32)
        total += tl.sum(vals)
        sq += tl.sum(vals * vals)
    tl.store(sum_ptr + f, total)
    tl.store(sqsum_ptr + f, sq)


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                     mean_ptr, var_ptr, hw, eps,
                     BLOCK_HW: tl.constexpr):
    f = tl.program_id(0)
    mean = tl.load(mean_ptr + f)
    var = tl.load(var_ptr + f)
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + f)
    b = tl.load(bias_ptr + f)
    base = f * hw
    for off in range(0, hw, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        vals = tl.load(x_ptr + base + idx).to(tl.float32)
        y = (vals - mean) * rstd * w + b
        res = y + y * y
        tl.store(out_ptr + base + idx, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('mean', torch.zeros(num_features))
        self.register_buffer('var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        num_features = self.num_features
        hw = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        sum_buf = torch.empty(num_features, device=x.device, dtype=torch.float32)
        sqsum_buf = torch.empty(num_features, device=x.device, dtype=torch.float32)
        mean_buf = torch.empty(num_features, device=x.device, dtype=torch.float32)
        var_buf = torch.empty(num_features, device=x.device, dtype=torch.float32)

        BLOCK_HW = 1024
        _bn_stats_kernel[(num_features,)](
            x, sum_buf, sqsum_buf, hw, self.eps,
            BLOCK_HW=BLOCK_HW)

        n = hw
        mean = sum_buf / n
        var = sqsum_buf / n - mean * mean
        tl_mean = mean
        tl_var = var
        # store mean/var via a tiny kernel-free path: use torch for the 64-elem reduction
        mean_buf.copy_(mean)
        var_buf.copy_(var)

        _bn_apply_kernel[(num_features,)](
            x, out, self.weight, self.bias,
            mean_buf, var_buf, hw, self.eps,
            BLOCK_HW=BLOCK_HW)
        return out
