import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_features, batch, eps,
    BLOCK: tl.constexpr,
):
    feat = tl.program_id(0)
    if feat >= num_features:
        return
    total = tl.zeros([1], dtype=tl.float32)
    total_sq = tl.zeros([1], dtype=tl.float32)
    for start in range(0, batch, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        mask = rows < batch
        vals = tl.load(x_ptr + rows * num_features + feat, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / batch
    var = total_sq / batch - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + feat)
    b = tl.load(bias_ptr + feat)
    for start in range(0, batch, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        mask = rows < batch
        vals = tl.load(x_ptr + rows * num_features + feat, mask=mask, other=0.0)
        y = (vals - mean) * rstd * w + b
        result = (y != 0.1)
        tl.store(out_ptr + rows * num_features + feat, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, num_features = x.shape
        out = torch.empty((batch, num_features), dtype=torch.bool, device=x.device)
        grid = (num_features,)
        _bn1d_kernel[grid](
            x, self.weight, self.bias, out,
            num_features, batch, self.eps,
            BLOCK=256,
        )
        return out
