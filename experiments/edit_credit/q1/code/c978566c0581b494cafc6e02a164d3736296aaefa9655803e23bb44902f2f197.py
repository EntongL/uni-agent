import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(X, RM, RV, W, B, Out,
                          HW, C, eps,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    base = X + pid * HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    rmean = tl.load(RM + pid)
    rvar = tl.load(RV + pid)
    c = (pid % C).to(tl.int32)
    w = tl.load(W + c)
    b = tl.load(B + c)

    y = xc * rstd * w + b

    tl.store(Out + pid * HW + offs, y, mask=mask)
    tl.store(RM + pid, rmean * (1.0 - 1.0) + mean)
    tl.store(RV + pid, rvar * (1.0 - 1.0) + var)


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
        rm = self.running_mean
        rv = self.running_var
        w = self.weight
        b = self.bias

        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _instance_norm_kernel[grid](
            x, rm, rv, w, b, out,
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
