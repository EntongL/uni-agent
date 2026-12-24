import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W, HW,
    RB: tl.constexpr, CB: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    w = tl.load(w_ptr + pid_c)

    row_off = tl.arange(0, RB)
    col_off = tl.arange(0, CB)
    mask = (row_off[:, None] * CB + col_off[None, :]) < HW

    base = pid_n * C * HW + pid_c * HW
    idx = base + (row_off[:, None] * CB + col_off[None, :])

    x1 = tl.load(x_ptr + idx, mask=mask, other=0.0)
    prelu1 = tl.where(x1 >= 0.0, x1, w * x1)
    sumsq = tl.sum(prelu1 * prelu1)

    norm = tl.rsqrt(sumsq + 1e-12)

    x2 = tl.load(x_ptr + idx, mask=mask, other=0.0)
    prelu2 = tl.where(x2 >= 0.0, x2, w * x2)
    out = prelu2 * norm
    tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W

        w = self.prelu.weight  # shape (num_parameters,)
        if w.numel() == 1:
            w = w.expand(C).contiguous()

        CB = 32
        RB = triton.cdiv(HW, CB)
        grid = (C, N)
        _prelu_normalize_kernel[grid](x, w, out, C, H, W, HW, RB=RB, CB=CB)
        return out
