import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    C, HW, eps,
    BLK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = n * C * HW + c * HW
    # compute mean and var over HW
    hw = tl.arange(0, BLK_HW)
    mask = hw < HW
    x = tl.load(x_ptr + base + hw, mask=mask, other=0.0)
    mean = tl.sum(x) / HW
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / HW
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    y = (x - mean) * inv_std * w + b
    tl.store(out_ptr + base + hw, y, mask=mask)
    # update running stats (momentum 0.1)
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    tl.store(running_mean_ptr + c, 0.9 * rm + 0.1 * mean)
    tl.store(running_var_ptr + c, 0.9 * rv + 0.1 * var)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('running_mean1', torch.zeros(num_features1))
        self.register_buffer('running_var1', torch.ones(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))
        self.register_buffer('running_mean2', torch.zeros(num_features2))
        self.register_buffer('running_var2', torch.ones(num_features2))
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLK_HW = max(16, triton.next_power_of_2(HW))
        _bn_kernel[(B, C1)](
            x1, self.weight1, self.bias1, self.running_mean1, self.running_var1,
            out[:, :C1], C1, HW, self.eps, BLK_HW=BLK_HW,
        )
        _bn_kernel[(B, C2)](
            x2, self.weight2, self.bias2, self.running_mean2, self.running_var2,
            out[:, C1:], C2, HW, self.eps, BLK_HW=BLK_HW,
        )
        return out
