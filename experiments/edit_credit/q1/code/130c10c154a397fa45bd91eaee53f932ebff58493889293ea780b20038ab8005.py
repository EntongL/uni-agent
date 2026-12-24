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
):
    pid = tl.program_id(0)
    n = pid // (H * W)
    rem = pid % (H * W)
    hw = rem % W
    h = (rem // W) % H

    x_base = x_ptr + n * C * H * W + h * W + hw

    # max over C of PReLU(x, w_c), per-channel scalar weight
    m = tl.full((), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        xv = tl.load(x_base + c * H * W)
        wc = tl.load(weight_ptr + c)
        pv = tl.where(xv > 0, xv, wc * xv)
        m = tl.maximum(m, pv)
    tl.store(out_ptr + pid, m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)
        weight = self.prelu.weight
        pid = H * W * N
        if pid > 65535:
            pid = 65535
        _prelu_max_kernel[(pid,)](x, weight, out, N, C, H, W)
        return out
