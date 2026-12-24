import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_norm_channel(x_ptr, w_ptr, out_ptr, C, HW, N,
                        BC: tl.constexpr, BH: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_n = tl.program_id(2)

    hw = pid_h * HW + pid_w  # spatial pixel index

    bc = tl.arange(0, BC)
    mask_c = bc < C
    rh = tl.arange(0, BH)
    mask_h = rh < N
    mask = mask_c[:, None] & mask_h[None, :]

    # NCHW layout: x[n, c, h, w] -> offset n*C*HW + c*HW + hw
    idx = pid_n * C * HW + bc[:, None] * HW + hw + rh[None, :] * C * HW

    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    w = tl.load(w_ptr + bc, mask=mask_c, other=0.0)  # per-channel slope
    prelu = tl.where(x > 0.0, x, w[:, None] * x)
    ss = tl.sum(prelu * prelu)
    ss = ss + 1e-12
    inv = tl.rsqrt(ss)
    out = prelu * inv
    tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        w = self.prelu.weight
        if w.numel() == 1:
            w = w.expand(C).contiguous()
        BC = 32
        BH = 128
        _prelu_norm_channel[(H, W, N)](x, w, out, C, HW, N, BC=BC, BH=BH)
        return out
