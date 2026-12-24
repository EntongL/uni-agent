import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_flip_kernel(X, OUT,
                       N, C, H, W, HOUT, WOUT, pv,
                       R0, C0, R1, C1,
                       BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    rs = pid_r * BR + tl.arange(0, BR)
    cs = pid_c * BC + tl.arange(0, BC)

    r_in = (HOUT - 1 - rs) - 2
    c_in = (WOUT - 1 - cs) - 2
    b = N - 1 - pid_n
    ci = 0

    in_idx = ((b * C + ci) * H + r_in)[:, None] * W + c_in[None, :]
    in_m = (r_in >= 0)[:, None] & (r_in < H)[:, None] & \
           (c_in >= 0)[None, :] & (c_in < W)[None, :]
    v = tl.load(X + in_idx, mask=in_m, other=pv)

    core = (rs >= R0) & (rs <= R1) & (cs >= C0) & (cs <= C1)
    val = tl.where(core[None, :], v, pv)

    out_idx = ((pid_n * C + 0) * HOUT + rs)[:, None] * WOUT + cs[None, :]
    out_m = (rs < HOUT)[:, None] & (cs < WOUT)[None, :]
    tl.store(OUT + out_idx, val, mask=out_m)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.pv = float(padding_value)

    def forward(self, x):
        N, C, H, W = x.shape
        HOUT = H + 4
        WOUT = W + 4
        pv = float(self.pv)

        out = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

        BR = 8
        BC = 64
        grid = (triton.cdiv(HOUT, BR), triton.cdiv(WOUT, BC), N)
        _pad2d_flip_kernel[grid](x, out, N, C, H, W, HOUT, WOUT, pv,
                                 2, 2, H + 1, W + 1, BR=BR, BC=BC)
        return out
