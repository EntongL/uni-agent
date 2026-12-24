import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sig2_min(xp, op, HW, N2: tl.constexpr, BL: tl.constexpr):
    pid = tl.program_id(0)
    hw = tl.arange(0, BL)
    i2 = tl.arange(0, N2)
    off2 = hw[None, :] * N2 + i2[:, None]
    m2 = hw[None, :] < HW
    x2 = tl.load(xp + off2, mask=m2, other=0.0)
    s2 = tl.sigmoid(x2)
    a = tl.min(s2, axis=0)
    b = tl.min(a, axis=0)
    op_off = tl.arange(0, HW)
    tl.store(op + op_off, b, mask=op_off < HW)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, H, W = x.shape
        hw = tl.arange(0, H * W)
        ic = tl.arange(0, IC)
        x = x.contiguous().float()
        xc = x.permute(0, 2, 3, 1).contiguous()
        xp = xc.reshape(B, H * W, IC)
        op = torch.empty(B, H * W, dtype=torch.float32, device=x.device)
        for b in range(B):
            _sig2_min[(1,)](xp[b].reshape(H * W, IC), op[b], H * W, N2=IC, BL=H * W)
        return op.reshape(B, H, W)


def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]


batch_size = 128
in_channels = 3
out_channels = 16
height, width = 32, 32
kernel_size = 3
stride = 1
padding = 1
bias_shape = (out_channels, 1, 1)
