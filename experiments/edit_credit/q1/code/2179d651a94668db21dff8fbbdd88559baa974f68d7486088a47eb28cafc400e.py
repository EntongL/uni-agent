import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rim_kernel(x_ptr, y_ptr, out_ptr,
                W, R, H_W, N_P_Q, N_Q):
    pid = tl.program_id(0)
    # Each program owns one contiguous W-wide block of y.
    # y is fully contiguous; its W blocks are laid out linearly:
    #   block b = (m * N + n) * P + p,  y offset base = b * W + w
    # x source channel for block b is c = n // R, and x's contiguous
    # (H*W) sub-block stride is H_W, so x offset = m * N_P_Q + (c // R) * H_W + p * W.
    base = pid * W
    m = base // N_P_Q
    rem = base - m * N_P_Q
    n = rem // N_Q
    p = rem - n * N_Q
    x_base = m * N_P_Q + (n // R) * H_W + p * W

    w = tl.arange(0, W)
    xv = tl.load(x_ptr + x_base + w)
    yv = tl.load(y_ptr + base + w)
    r = tl.maximum(xv, yv)
    tl.store(out_ptr + base + w, r)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        x = x.contiguous()
        y = y.contiguous()
        B, C, H, W = x.shape
        N = C * R
        M = B
        P = H
        Q = W
        N_P_Q = P * Q
        N_Q = Q
        H_W = H * W
        out = torch.empty_like(y)
        grid = (M * N * P,)
        _rim_kernel[grid](x, y, out, tl.constexpr(W), R, H_W, N_P_Q, N_Q)
        return out
