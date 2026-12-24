import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_over_channels_kernel(x_ptr, out_ptr,
                               HW, C: tl.constexpr,
                               BLK: tl.constexpr):
    b = tl.program_id(0)
    xbase = x_ptr + b * (C * HW)
    offs = tl.arange(0, BLK)
    for i in range(0, HW, BLK):
        mm = (i + offs) < HW
        acc = tl.load(xbase + 0 * HW + i + offs, mask=mm, other=0.0)
        for c in tl.static_range(1, C):
            v = tl.load(xbase + c * HW + i + offs, mask=mm, other=0.0)
            acc = acc * v
        tl.store(out_ptr + b * HW + i + offs, acc, mask=mm)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        bn_out = self.batchnorm2d(x)
        bn2 = bn_out.contiguous()
        out = torch.empty(B, 1, H, W, device=x.device, dtype=x.dtype)
        BLK = 128
        _prod_over_channels_kernel[(B,)](
            bn2, out, HW, C, BLK=BLK,
        )
        return out
