import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(X, W, B, Out,
                          HW, C, eps,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    base = X + pid * HW

    # Pass 1: mean and mean-square over the (H*W) spatial dims of this instance.
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / HW
    x2 = tl.where(mask, x * x, 0.0)
    mean_sq = tl.sum(x2, axis=0) / HW

    # Variance via E[x^2] - mean^2 (two-pass, stable for ~unit-variance inputs).
    var = mean_sq - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    c = (pid % C).to(tl.int32)
    w = tl.load(W + c)
    b = tl.load(B + c)

    # Pass 2: normalize and apply the per-channel affine.
    y = (x - mean) * rstd * w + b
    tl.store(Out + pid * HW + offs, y, mask=mask)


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
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        w = self.weight
        b = self.bias

        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _instance_norm_kernel[grid](
            x, w, b, out,
            HW, C, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    batch_size, num_features = 64, 128
    height, width = 32, 32
    eps, momentum = 1e-05, 0.1
    ref = Model(num_features, eps, momentum).eval()
    new = ModelNew(num_features, eps, momentum).eval()
    x = torch.randn(batch_size, num_features, height, width)
    r = F.instance_norm(x, ref.running_mean, ref.running_var, ref.weight, ref.bias, False, momentum, eps)
    n = new(x)
    print("max diff", (r - n).abs().max().item())
