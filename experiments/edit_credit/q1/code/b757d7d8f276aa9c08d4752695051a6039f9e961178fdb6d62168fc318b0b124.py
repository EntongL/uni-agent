import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(
    x_ptr, weight_ptr, bias_ptr,
    out_ptr, out_c_stride,
    C, HW, out_c_offset, eps,
    BLK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = n * C * HW + c * HW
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
    out_base = n * out_c_stride + (c + out_c_offset) * HW
    tl.store(out_ptr + out_base + hw, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))
        self.eps = 1e-5

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((B, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        out_c_stride = (C1 + C2) * HW
        BLK_HW = max(16, triton.next_power_of_2(HW))
        _bn_kernel[(B, C1)](
            x1, self.weight1, self.bias1,
            out, out_c_stride, C1, HW, 0, self.eps, BLK_HW=BLK_HW,
        )
        _bn_kernel[(B, C2)](
            x2, self.weight2, self.bias2,
            out, out_c_stride, C2, HW, C1, self.eps, BLK_HW=BLK_HW,
        )
        return out
