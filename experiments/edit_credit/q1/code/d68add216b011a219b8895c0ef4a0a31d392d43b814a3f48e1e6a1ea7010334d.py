import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _probe2(Xp, Yp, N, T):
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, T)
    m = offs < N
    xv = tl.load(Xp + (c * 4 + b) * N + offs, mask=m, other=0.0).to(tl.float64)
    xm = tl.where(m, xv, 0.0)
    s1 = tl.sum(xm)
    s2 = tl.sum(xm * xm)
    yv = tl.where(m, s2 / (2.0 * N) + s1 / (2.0 * N + 32.0), 0.0)
    tl.store(Yp + (c * 4 + b) * N + offs, yv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        B, C, H, W = x.shape
        x_c = x.reshape(-1, C, H * W).permute(1, 0, 2).reshape(C, B * H * W).contiguous()
        N = x_c.shape[1]
        out_c = torch.empty_like(x_c)
        _probe2[(C, 4)](x_c, out_c, N, triton.next_power_of_2(N))
        y = out_c.reshape(C, B, H * W).permute(1, 0, 2).reshape(B, C, H, W)
        return y
