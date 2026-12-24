import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel(x_ptr, weight_ptr, bias_ptr,
                    running_mean_ptr, running_var_ptr, out_ptr,
                    HW, C: tl.constexpr,
                    BLK: tl.constexpr):
    b = tl.program_id(0)
    xbase = x_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    w0 = tl.load(weight_ptr + 0).to(tl.float32)
    b0 = tl.load(bias_ptr + 0).to(tl.float32)
    rm0 = tl.load(running_mean_ptr + 0).to(tl.float32)
    rv0 = tl.load(running_var_ptr + 0).to(tl.float32)
    acc = tl.load(xbase + 0 * HW + offs).to(tl.float32) * (w0 * (1.0 / tl.sqrt(rv0 + 1e-5))) + (w0 * rm0 + b0)
    for c in tl.static_range(1, C):
        w = tl.load(weight_ptr + c).to(tl.float32)
        bb = tl.load(bias_ptr + c).to(tl.float32)
        rm = tl.load(running_mean_ptr + c).to(tl.float32)
        rv = tl.load(running_var_ptr + c).to(tl.float32)
        x = tl.load(xbase + c * HW + offs).to(tl.float32)
        acc = acc * (x * (w * (1.0 / tl.sqrt(rv + 1e-5))) + (w * rm + bb))
    tl.store(out_ptr + b * HW + offs, acc.to(out_ptr.dtype.element_ty))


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

        out = torch.empty(B, 1, H, W, device=x2.device, dtype=dtype)

        BLK = 128
        _bn_prod_kernel[(B,)](
            x2, weight, bias, running_mean, running_var, out,
            HW, C, BLK=BLK,
        )
        return out
