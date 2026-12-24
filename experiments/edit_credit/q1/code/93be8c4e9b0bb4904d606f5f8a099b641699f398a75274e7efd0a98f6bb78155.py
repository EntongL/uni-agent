import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_fused_kernel(
    X,            # input base pointer, shape (B, C, H, W) contiguous
    OUT,          # output base pointer, same shape
    WGT,          # weight, shape (C)
    BIAS,         # bias, shape (C)
    C, H, W,      # dims
    eps,
    AFFINE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per (b, c) slice. Each slice is contiguous over H*W.
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = (pid_b * C + pid_c) * (H * W)
    total = H * W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x) / total
    sq = tl.sum(x * x) / total
    var = sq - (mean * mean)
    rstd = 1.0 / tl.sqrt(var + eps)

    if AFFINE:
        w = tl.load(WGT + pid_c)
        b = tl.load(BIAS + pid_c)
    else:
        w = 1.0
        b = 0.0

    y = (x - mean) * rstd * w + b
    tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        total = H * W

        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(total)

        _groupnorm_fused_kernel[(B, C)](
            x, out,
            self.weight if self.affine else x,
            self.bias if self.affine else x,
            C, H, W, self.eps,
            AFFINE=self.affine, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    ref = torch.nn.GroupNorm(1024, 1024, eps=1e-5, affine=True)
    cand = ModelNew(1024, 1e-5, True)
    with torch.no_grad():
        cand.weight.copy_(ref.weight)
        cand.bias.copy_(ref.bias)
    xin = torch.randn(512, 1024, 28, 28)
    xr = ref(xin.clone())
    xc = cand(xin.clone())
    print("max abs diff:", (xr - xc).abs().max().item())
