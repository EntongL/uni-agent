import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, OUT,
                           N, C, H, W, Ho, Wo):
    # One program per output element: pid_n batch, pid_c channel, pid_h out row, pid_w out col
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    base = (pid_n * C + pid_c) * H * W

    row0 = 2 * pid_h
    row1 = 2 * pid_h + 1
    col0 = 2 * pid_w
    col1 = 2 * pid_w + 1

    ptr00 = X + base + row0 * W + col0
    ptr01 = X + base + row0 * W + col1
    ptr10 = X + base + row1 * W + col0
    ptr11 = X + base + row1 * W + col1

    v00 = tl.load(ptr00).to(tl.float32)
    v01 = tl.load(ptr01).to(tl.float32)
    v10 = tl.load(ptr10).to(tl.float32)
    v11 = tl.load(ptr11).to(tl.float32)

    v00 = tl.maximum(v00, 0.0)
    v01 = tl.maximum(v01, 0.0)
    v10 = tl.maximum(v10, 0.0)
    v11 = tl.maximum(v11, 0.0)

    res = (v00 + v01 + v10 + v11) * 0.25

    obase = (pid_n * C + pid_c) * Ho * Wo
    tl.store(OUT + obase + pid_h * Wo + pid_w, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        Ho = H // 2
        Wo = W // 2
        out = torch.empty((N, C, Ho, Wo), dtype=x.dtype, device=x.device)

        grid = (N, C, Ho, Wo)
        _relu_avgpool2d_kernel[grid](x, out, N, C, H, W, Ho, Wo)
        return out
