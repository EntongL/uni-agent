import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(X, Weight, Bias, Out,
               N, HW, eps,
               BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
    hw = tl.arange(0, BLOCK)
    mask = hw < HW
    # Accumulate sum and sum-of-squares over the whole batch for channel c
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in range(0, N):
        x = tl.load(X + n * HW + base + hw, mask=mask, other=0.0).to(tl.float32)
        total += x
        total2 += x * x
    mean = tl.sum(total) / (N * HW)
    var = tl.sum(total2) / (N * HW) - mean * mean
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(Weight + c).to(tl.float32)
    b = tl.load(Bias + c).to(tl.float32)
    for n in range(0, N):
        x = tl.load(X + n * HW + base + hw, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv * w + b
        tl.store(Out + n * (2 * HW) + base + hw, y.to(Out.dtype.element_ty), mask=mask)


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
        N, _, H, W = x1.shape
        HW = H * W
        eps = self.bn1.eps
        out = torch.empty((N, C1 + C2, H, W),
                          dtype=x1.dtype, device=x1.device)
        BLOCK = triton.next_power_of_2(HW)

        _bn_kernel[(C1,)](
            x1, self.bn1.weight, self.bn1.bias, out[:, :C1],
            N, HW, eps, BLOCK=BLOCK)
        _bn_kernel[(C2,)](
            x2, self.bn2.weight, self.bn2.bias, out[:, C1:],
            N, HW, eps, BLOCK=BLOCK)
        return out
