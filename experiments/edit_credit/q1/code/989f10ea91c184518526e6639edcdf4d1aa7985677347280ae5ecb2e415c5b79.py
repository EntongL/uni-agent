import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instancenorm3d_mish_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    num_features,
    D,
    H,
    W,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) instance.
    n = tl.program_id(0)
    c = tl.program_id(1)

    # Spatial size for this instance
    spatial = D * H * W

    # Load the whole instance (spatial elements) to compute mean/var.
    # Loop over spatial in tiles.
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, spatial, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < spatial
        vals = tl.load(x_ptr + (n * num_features + c) * spatial + offs, mask=mask, other=0.0)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / spatial
    var = total_sq / spatial - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Write normalized + mish output
    for start in range(0, spatial, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < spatial
        vals = tl.load(x_ptr + (n * num_features + c) * spatial + offs, mask=mask, other=0.0)
        norm = (vals - mean) * rstd
        y = norm * w + b
        # mish: y * tanh(softplus(y)) = y * tanh(ln(1 + exp(y)))
        softplus = tl.math.log1p(tl.exp(y))
        mish = y * tl.math.tanh(softplus)
        tl.store(out_ptr + (n * num_features + c) * spatial + offs, mish, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        x = x.contiguous()
        n, c, d, h, w = x.shape
        out = torch.empty_like(x)
        if self.affine:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.ones(c, device=x.device)
            bias = torch.zeros(c, device=x.device)
        grid = (n, c)
        _instancenorm3d_mish_kernel[grid](
            x, weight, bias, out,
            c, d, h, w,
            self.eps,
            BLOCK=128,
        )
        return out
