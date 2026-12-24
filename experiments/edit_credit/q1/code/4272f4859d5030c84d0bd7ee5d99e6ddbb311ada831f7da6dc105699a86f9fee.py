import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(
    x_ptr,      # (N, C, H, W)
    weight_ptr, # (C,)
    out_ptr,    # (N, H, W)
    N, C, H, W,
    C_pad,      # multiple of C, >= C, <= 32
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // (H * W)
    rem = pid % (H * W)
    hw = rem % W
    h = (rem // W) % H

    x_base = x_ptr + n * C * H * W + h * W + hw

    # per-channel PReLU weights (padded lanes, masked)
    w = tl.load(weight_ptr + tl.arange(0, C_pad), mask=tl.arange(0, C_pad) < C, other=0.0)
    # max over C of PReLU(x, w)
    m = tl.full((C_pad,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        xv = tl.load(x_base + c * H * W)
        pv = tl.where(xv > 0, xv, w * xv)
        m = tl.maximum(m, pv)
    tl.store(out_ptr + pid, tl.max(m))


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)
        weight = self.prelu.weight
        C_pad = _next_pow2(C)
        if C_pad > 32:
            C_pad = 32
        pid = H * W * N
        if pid > 65535:
            pid = 65535
        _prelu_max_kernel[(pid,)](x, weight, out, N, C, H, W, C_pad, 1)
        return out
