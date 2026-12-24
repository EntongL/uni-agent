import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_scale_mul_kernel(x_ptr, out_ptr, SF,
                          C: tl.constexpr, HW: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    # element e -> flat index b*CHW + c*HW + h*W + w
    CHW = C * HW
    b = e // CHW
    rem = e - b * CHW
    c = rem // HW
    h = (rem - c * HW) // W
    w = (rem - c * HW) - h * W

    off = b * CHW + c * HW + h * W + w
    x = tl.load(x_ptr + off)              # x[b, c, h, w]

    # per-(b,w) channel max over the C contiguous c values (same h, same w)
    m = tl.full((), float("-inf"), tl.float32)
    for cc in tl.range(0, C):
        vc = tl.load(x_ptr + b * CHW + cc * HW + h * W + w)
        m = tl.maximum(m, vc)

    r = x * SF * m
    tl.store(out_ptr + off, r)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.dims = int(dims)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        SF = self.scaling_factor
        N = x.numel()

        _max_scale_mul_kernel[(N,)](x, out, SF, C=C, HW=HW, W=W)
        return out
