import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_addcmul_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    batch, num_features, height, width,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel (feature) f.
    # x layout: (batch, num_features, height, width)
    # Use running stats (eval mode behavior)
    f = tl.program_id(0)

    hw = height * width
    base = f * hw
    total = batch * hw

    rm = tl.load(running_mean_ptr + f)
    rv = tl.load(running_var_ptr + f)
    rstd = tl.rsqrt(rv + eps)
    w = tl.load(weight_ptr + f)
    b = tl.load(bias_ptr + f)

    for i in range(0, tl.cdiv(total, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        y = (vals - rm) * rstd * w + b
        out = y + y * y
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.batch_norm.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        num_features = self.num_features
        height = x.shape[2]
        width = x.shape[3]
        BLOCK = 4096
        grid = (num_features,)
        _batchnorm_addcmul_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var, out,
            batch, num_features, height, width,
            self.eps,
            BLOCK=BLOCK,
        )
        return out
