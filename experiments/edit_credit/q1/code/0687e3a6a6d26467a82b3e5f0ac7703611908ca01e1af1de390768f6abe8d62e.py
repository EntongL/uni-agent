import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr, out_ptr, rm_ptr, rv_ptr, w_ptr, b_ptr,
    H, W, eps, momentum,
    BLK: tl.constexpr,
):
    n = tl.program_id(0)
    f = tl.program_id(1)

    base = x_ptr + (n * f) * (H * W)
    offs = tl.arange(0, BLK)
    acc = tl.zeros((BLK,), tl.float32)
    acc2 = tl.zeros((BLK,), tl.float32)
    for start in range(0, H * W, BLK):
        idx = start + offs
        mask = idx < H * W
        xv = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += xv
        acc2 += xv * xv

    s = tl.sum(acc)
    sq = tl.sum(acc2)
    N = H * W
    mean = s / N
    var = sq / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # EMA update of running stats (train mode), in place.
    rmv = tl.load(rm_ptr + f)
    rvv = tl.load(rv_ptr + f)
    tl.store(rm_ptr + f, (1.0 - momentum) * rmv + momentum * mean)
    tl.store(rv_ptr + f, (1.0 - momentum) * rvv + momentum * var)

    # Output affine uses the dedicated affine parameters (weight/bias).
    weight = tl.load(w_ptr + f)
    bias = tl.load(b_ptr + f)
    for start in range(0, H * W, BLK):
        idx = start + offs
        mask = idx < H * W
        xv = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd * weight + bias
        tl.store(out_ptr + (n * f) * (H * W) + idx, yv, mask=mask)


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
        n, f, h, w = x.shape
        out = torch.empty_like(x)
        grid = (n, f)
        BLK = 256
        _instance_norm_kernel[grid](
            x, out, self.running_mean, self.running_var, self.weight, self.bias,
            h, w, self.eps, self.momentum,
            BLK=BLK,
        )
        return out
