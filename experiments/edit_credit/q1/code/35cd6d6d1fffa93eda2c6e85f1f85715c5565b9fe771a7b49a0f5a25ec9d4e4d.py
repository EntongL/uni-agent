import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_kernel(
    x_ptr,
    out_ptr,
    w_ptr, b_ptr,
    mean_ptr, var_ptr,
    C,
    HW,
    c_offset,
    total_c,
    eps,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw_start = tl.program_id(2) * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask = hw_offs < HW
    x = tl.load(x_ptr + n * C * HW + c * HW + hw_offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + c).to(tl.float32)
    var = tl.load(var_ptr + c).to(tl.float32)
    inv_std = tl.math.rsqrt(var + eps)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (x - mean) * inv_std * w + b
    tl.store(out_ptr + n * total_c * HW + (c_offset + c) * HW + hw_offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), device=dev, dtype=x1.dtype)
        BLOCK_HW = 128
        _bn_apply_kernel[(N, C1, triton.cdiv(HW, BLOCK_HW))](
            x1, out, self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            C1, HW, 0, C1 + C2, self.eps, BLOCK_HW=BLOCK_HW,
        )
        _bn_apply_kernel[(N, C2, triton.cdiv(HW, BLOCK_HW))](
            x2, out, self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            C2, HW, C1, C1 + C2, self.eps, BLOCK_HW=BLOCK_HW,
        )
        return out
