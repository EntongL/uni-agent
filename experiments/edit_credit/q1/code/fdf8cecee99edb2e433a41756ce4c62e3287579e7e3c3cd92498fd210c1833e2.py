import torch
import triton
import triton.language as tl


@triton.jit
def _c1_kernel(X, OUT, S, SO, CB, CBO, CW, CWO,
               BLOCK_C: tl.constexpr,
               CB: tl.constexpr, CW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs_c = tl.arange(0, CB)
    offs_w = tl.arange(0, CW)
    offs_2d = offs_c[:, None] * CB + offs_w[None, :]
    x_off = pid_b * S + pid_h * SO + offs_2d
    x = tl.load(X + x_off)
    r = tl.cumsum(x, 0)
    out_off = pid_b * SO + pid_h * CB + offs_2d
    tl.store(OUT + out_off, r)


@triton.jit
def _add_kernel(A, B, OUT, S, SO, CB, CBO, CW, CWO,
                CB: tl.constexpr, CW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs_c = tl.arange(0, CB)
    offs_w = tl.arange(0, CW)
    offs_2d = offs_c[:, None] * CB + offs_w[None, :]
    x_off = pid_b * S + pid_h * SO + offs_2d
    a = tl.load(A + x_off)
    b = tl.load(B + x_off)
    out_off = pid_b * SO + pid_h * CB + offs_2d
    tl.store(OUT + out_off, a + b)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        cum = torch.empty_like(x)
        res = torch.empty_like(x)
        if x.numel() == 0:
            return cum
        S = C * H * W
        SO = H * W
        _c1_kernel[(B, H, W)](x, cum, S, SO, C, H, W, 1,
                              BLOCK_C=1, CB=1, CW=1)
        _add_kernel[(B, H, W)](x, cum, res, S, SO, C, H, W, 1,
                               CB=1, CW=1)
        return res
