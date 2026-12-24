import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr, mean_ptr, var_ptr,
                     eps, C, H, W, BLOCK: tl.constexpr):
    # training-mode BatchNorm2d using per-channel batch mean/var
    # y = (x - mean) / sqrt(var + eps) * weight + bias
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = n * C * H * W + c * H * W
    total = H * W
    mean = tl.load(mean_ptr + c).to(tl.float32)
    var = tl.load(var_ptr + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        dev = x1.device
        out1 = torch.empty((N, C1, H, W), dtype=x1.dtype, device=dev)
        out2 = torch.empty((N, C2, H, W), dtype=x2.dtype, device=dev)

        BLOCK = 1024
        total1 = N * H * W
        mean1 = torch.mean(x1.view(N, C1, -1), dim=(0, 2))
        var1 = torch.var(x1.view(N, C1, -1), dim=(0, 2), unbiased=False)
        total2 = N * H * W
        mean2 = torch.mean(x2.view(N, C2, -1), dim=(0, 2))
        var2 = torch.var(x2.view(N, C2, -1), dim=(0, 2), unbiased=False)

        _bn_apply_kernel[(C1, N)](x1, out1, self.w1, self.b1, mean1, var1,
                                  self.eps, C1, H, W, BLOCK=BLOCK)
        _bn_apply_kernel[(C2, N)](x2, out2, self.w2, self.b2, mean2, var2,
                                  self.eps, C2, H, W, BLOCK=BLOCK)
        return torch.cat([out1, out2], dim=1)
