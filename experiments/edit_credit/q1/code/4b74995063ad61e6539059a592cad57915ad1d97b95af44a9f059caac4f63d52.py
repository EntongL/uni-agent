import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W,
    CBLK: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    HW = H * W
    base = pid_n * C * HW + pid_c * HW

    offs = tl.arange(0, CBLK)
    mask = offs < HW

    # First pass: PReLU on this (n, c, :) slice and accumulate sumsq.
    # weight depends on channel c, which is constant across the slice.
    w = tl.load(w_ptr + pid_c)
    x1 = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    prelu = tl.where(x1 >= 0.0, x1, w * x1)
    sumsq = tl.sum(prelu * prelu)

    norm = tl.rsqrt(sumsq + 1e-12)

    # Second pass: reload, apply PReLU again, normalize, store.
    x2 = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    prelu2 = tl.where(x2 >= 0.0, x2, w * x2)
    out = prelu2 * norm
    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        CBLK = triton.next_power_of_2(HW)

        w = self.prelu.weight  # shape (C,)
        # If PReLU was built with a scalar init / single param, weight is a 1-d tensor
        # of size num_parameters. nn.PReLU with num_parameters=C gives size C.
        if w.numel() == 1:
            w = w.expand(C).contiguous()

        grid = (C, N)
        _prelu_normalize_kernel[grid](x, w, out, C, H, W, CBLK=CBLK)
        return out
