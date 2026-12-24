import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(X, RunningMean, RunningVar, Weight, Bias, Out,
               HW, eps,
               BLOCK: tl.constexpr):
    c = tl.program_id(0)
    hw = tl.arange(0, BLOCK)
    mask = hw < HW
    x = tl.load(X + c * HW + hw, mask=mask, other=0.0)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(Weight + c)
    b = tl.load(Bias + c)
    y = xc * inv * w + b
    tl.store(Out + c * HW + hw, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        C1 = self.num_features1
        C2 = self.num_features2
        H, W = x1.shape[2], x1.shape[3]
        HW = H * W
        eps = self.bn1.eps
        out = torch.empty((x1.shape[0], C1 + C2, H, W),
                          dtype=x1.dtype, device=x1.device)
        BLOCK = triton.next_power_of_2(HW)

        _bn_kernel[(C1,)](
            x1, self.bn1.running_mean, self.bn1.running_var,
            self.bn1.weight, self.bn1.bias, out[:, :C1],
            HW, eps, BLOCK=BLOCK)
        _bn_kernel[(C2,)](
            x2, self.bn2.running_mean, self.bn2.running_var,
            self.bn2.weight, self.bn2.bias, out[:, C1:],
            HW, eps, BLOCK=BLOCK)
        return out
