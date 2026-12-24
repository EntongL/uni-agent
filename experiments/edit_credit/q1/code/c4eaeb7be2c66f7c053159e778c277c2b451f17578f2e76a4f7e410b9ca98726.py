import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    B, C, T,
    out_t,
    lam,
    K, S,
    BLK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    t0 = pid_t * S

    offs = tl.arange(0, BLK)
    base = x_ptr + (pid_b * C + pid_c) * T + t0
    total = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)
    cnt = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)

    for k in range(K):
        pos = t0 + k + offs
        m = pos < T
        xv = tl.load(base + (k + offs), mask=m, other=0.0)
        hx = tl.where(tl.abs(xv) > lam, xv, 0.0)
        total += hx
        cnt += tl.where(m, 1.0, 0.0)

    res = total / cnt
    ooff = offs + pid_t * S
    om = ooff < out_t
    tl.store(out_ptr + (pid_b * C + pid_c) * out_t + ooff, res, mask=om)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lam = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)

    def forward(self, x):
        B, C, T = x.shape
        K = self.K
        S = self.S
        out_t = (T - K) // S + 1
        out = torch.empty((B, C, out_t), device=x.device, dtype=x.dtype)

        BLK = triton.next_power_of_2(S)
        BLK = max(BLK, 1)
        grid = (out_t, B, C)
        _hardshrink_avgpool1d_kernel[grid](
            x, out, B, C, T, out_t, self.lam, K, S, BLK=BLK,
        )
        return out
