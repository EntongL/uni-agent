import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, weight_ptr, bias_ptr,
                     running_mean_ptr, running_var_ptr,
                     mean_out_ptr, inv_std_out_ptr,
                     HW, C,
                     BLK: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float64)
    s = tl.sum(x, axis=0)
    sq = tl.sum(x * x, axis=0)
    mean = s / HW
    var = sq / HW - mean * mean
    var = tl.maximum(var, 0.0)
    rmean = tl.load(running_mean_ptr + pid).to(tl.float64)
    rsd = tl.load(running_var_ptr + pid).to(tl.float64)
    w = tl.load(weight_ptr + pid).to(tl.float64)
    b = tl.load(bias_ptr + pid).to(tl.float64)
    inv_std = 1.0 / tl.sqrt(rsd + 1e-5)
    tl.store(mean_out_ptr + pid, (w * rmean + b).to(x_ptr.dtype.element_ty))
    tl.store(inv_std_out_ptr + pid, (w * inv_std).to(x_ptr.dtype.element_ty))


@triton.jit
def _bn_prod_kernel(x_ptr, mean_ptr, inv_std_ptr, out_ptr,
                    HW, C,
                    BLK: tl.constexpr):
    b = tl.program_id(0)
    xbase = x_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    mask = offs < HW
    prod = tl.full((BLK,), 1.0, tl.float64)
    for c in range(C):
        x = tl.load(xbase + c * HW + offs, mask=mask, other=0.0).to(tl.float64)
        m = tl.load(mean_ptr + c).to(tl.float64)
        w = tl.load(inv_std_ptr + c).to(tl.float64)
        val = (x * w + m)
        prod = prod * val
    tl.store(out_ptr + b * HW + offs, prod.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        weight = self.batchnorm2d.weight
        bias = self.batchnorm2d.bias
        running_mean = self.batchnorm2d.running_mean
        running_var = self.batchnorm2d.running_var
        dtype = x2.dtype

        mean = torch.empty(C, device=x2.device, dtype=dtype)
        inv_std = torch.empty(C, device=x2.device, dtype=dtype)
        out = torch.empty(B, 1, H, W, device=x2.device, dtype=dtype)

        BLK1 = triton.next_power_of_2(max(1, HW))
        _bn_stats_kernel[(C,)](
            x2, weight, bias, running_mean, running_var, mean, inv_std,
            HW, C, BLK=BLK1,
        )

        BLK2 = 128
        _bn_prod_kernel[(B,)](
            x2, mean, inv_std, out, HW, C, BLK=BLK2,
        )
        return out
